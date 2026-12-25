"""Live/paper trading engine.

Async polling loop that:
1. Fetches latest candles from the exchange
2. Detects when a new candle is confirmed (closed)
3. Runs the strategy on confirmed candles
4. Executes signals through the exchange (paper or real)
5. Manages positions and risk

Uses the same Strategy interface as the backtest engine.
"""

from __future__ import annotations

import asyncio
import signal as signal_module
import time
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import structlog

from tradingbot.config import AppConfig
from tradingbot.core.enums import OrderSide, OrderStatus, OrderType, PositionSide, SignalType
from tradingbot.core.models import Order, Position, Signal
from tradingbot.exchange.base import BaseExchange
from tradingbot.exchange.ws_client import UpbitWebSocketClient
from tradingbot.live.control import control_path_for, read_pause
from tradingbot.live.order_manager import OrderManager
from tradingbot.live.state import StateManager
from tradingbot.notifications.telegram import TelegramNotifier
from tradingbot.risk.manager import RiskManager
from tradingbot.risk.pyramiding import (
    can_add_tranche,
    restore_entry_anchor,
    snapshot_entry_anchor,
)
from tradingbot.risk.validators import TradeValidator
from tradingbot.strategy.base import Strategy

logger = structlog.get_logger()

# WebSocket prices older than this (seconds) are treated as stale — the engine
# falls back to a fresh REST ticker rather than acting on a cached price.
WS_PRICE_MAX_AGE_SECONDS = 60.0
# Between candle polls, monitor prices / stop losses at this cadence (seconds)
# so stops are enforced in real time instead of only at candle close.
MONITOR_INTERVAL_SECONDS = 10.0
# Look for a newly closed candle at this cadence. Sleeping a whole timeframe
# instead acts hours after the close and drifts past candles entirely; already
# processed candles are skipped, so polling often is harmless.
CANDLE_POLL_SECONDS = 60
# The monitor records equity far less often than it runs: the 1000-snapshot cap
# would otherwise hold barely 3 hours of history at the 10s stop cadence.
EQUITY_RECORD_INTERVAL_SECONDS = 60.0
# Upbit rejects KRW orders below 5,000; leave headroom for fees and slippage so
# a rejected order doesn't loop through reconcile + notification every tick.
MIN_ORDER_VALUE_KRW = 5_500
# After a failed exit, suppress retries for this long per symbol.
# ponytail: fixed 60s backoff, make it exponential if one interval isn't enough.
EXIT_RETRY_BACKOFF_SECONDS = 60.0

# Timeframe to seconds
TIMEFRAME_SECONDS: dict[str, int] = {
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "4h": 14400,
    "1d": 86400,
}


def _order_has_fill(order: Order) -> bool:
    """True when the order carries real execution details, whatever its status.

    An Upbit market buy (ord_type='price') can settle as CANCELLED once the
    leftover KRW is returned, and a partial fill followed by a cancel looks the
    same. Both report the executed quantity and average price, so treating only
    FILLED as executed loses real fills. An unexecuted market order has no
    average price, so filled_price stays None — as does a freshly submitted
    order, which carries the requested quantity but no fill yet.
    """
    return order.status == OrderStatus.FILLED or (
        order.quantity > 0 and order.filled_price is not None
    )


class LiveEngine:
    """Async live/paper trading engine.

    Supports both paper and live modes. In live mode, integrates
    OrderManager for order lifecycle and TradeValidator for safety.
    """

    def __init__(
        self,
        strategy: Strategy,
        exchange: BaseExchange,
        config: AppConfig,
        state_manager: StateManager | None = None,
        notifier: TelegramNotifier | None = None,
        order_manager: OrderManager | None = None,
        trade_validator: TradeValidator | None = None,
        ws_client: UpbitWebSocketClient | None = None,
    ):
        self.strategy = strategy
        self.exchange = exchange
        self.config = config
        self.risk_manager = RiskManager(config.risk)
        self.state = state_manager or StateManager()
        self.notifier = notifier
        self.order_manager = order_manager
        self.trade_validator = trade_validator
        self.ws_client = ws_client  # UpbitWebSocketClient for real-time prices

        self._running = False
        # Operator kill-switch state, refreshed from the control file each
        # tick (see live/control.py). Blocks NEW entries only.
        self._entries_paused = False
        # Per-symbol last confirmed candle timestamp
        self._last_candle_ts: dict[str, datetime] = {}
        # Symbols held at startup whose exit must be re-evaluated on the first
        # tick — warmup marks the last closed candle as seen, which would
        # otherwise strand a strategy exit until the next candle closes.
        self._pending_restart_exit: set[str] = set()
        # Per-symbol monotonic deadline suppressing exit retries after a failure
        # (see _handle_exit) so a broken sell isn't re-sent every monitor tick.
        self._exit_retry_after: dict[str, float] = {}
        # Monotonic timestamp of the last monitor-path equity snapshot.
        self._last_equity_record: float | None = None

    async def run(self) -> None:
        """Start the trading loop. Supports multiple symbols."""
        self._running = True
        symbols = self.strategy.symbols
        timeframe = self.strategy.timeframe
        poll_seconds = min(CANDLE_POLL_SECONDS, TIMEFRAME_SECONDS.get(timeframe, 3600))

        # Install signal handlers for graceful shutdown
        loop = asyncio.get_running_loop()
        for sig in (signal_module.SIGINT, signal_module.SIGTERM):
            loop.add_signal_handler(sig, self._request_stop)

        ws_mode = self.ws_client is not None
        logger.info(
            "live_engine_start",
            symbols=symbols,
            timeframe=timeframe,
            poll_interval=f"{poll_seconds}s",
            mode="paper" if hasattr(self.exchange, "_feed") else "live",
            websocket=ws_mode,
        )

        # Load persisted state + restore real-money safety rails
        self._restore_state()
        if self.state.load_failed:
            # Trading continues on fresh baselines, but never silently: peak
            # equity and the daily counter just re-anchored at today's numbers.
            logger.warning("state_corrupted_baselines_reset", path=str(self.state.state_path))
            await self._notify_alert(
                "STATE CORRUPTED: safety baselines reset — ledger/peak re-anchor at current equity"
            )
        # Reconcile against the exchange's real holdings so a fill whose
        # response was lost before the Position was recorded is adopted (with a
        # protective stop) instead of running unmanaged, and a position the
        # exchange no longer backs is dropped before we try to sell it.
        await self._reconcile_with_exchange()
        if self.state.positions:
            logger.info("restored_positions", count=len(self.state.positions))

        # Initial warmup per symbol (parallel)
        warmup_candles = 200
        # Filters looking further back than the fetch window (e.g. a
        # realized_vol gate with a large rank_period) would silently compute
        # different values here than in the backtest that vetted them.
        needed = getattr(self.strategy, "min_history", 0)
        if needed > warmup_candles:
            logger.warning(
                "filter_history_truncated",
                needed=needed,
                fetched=warmup_candles,
                hint="live fetch window < filter lookback; live signals will "
                "drift from backtest — reduce filter periods",
            )
        warmup_tasks = [
            self.exchange.fetch_ohlcv(sym, timeframe, limit=warmup_candles) for sym in symbols
        ]
        warmup_results = await asyncio.gather(*warmup_tasks, return_exceptions=True)
        for sym, result in zip(symbols, warmup_results):
            if isinstance(result, BaseException):
                logger.warning("warmup_failed", symbol=sym, error=str(result))
                continue
            if len(result) >= 2:
                self._last_candle_ts[sym] = result.index[-2].to_pydatetime()
                # Hold a position across restart? The strategy may want OUT on
                # this last closed candle — flag it for a one-shot exit re-eval
                # on the first tick (entries on a pre-restart candle stay gated).
                if sym in self.state.positions:
                    self._pending_restart_exit.add(sym)
                logger.info("warmup_complete", symbol=sym, candles=len(result))

        # Start WebSocket in background if available (real-time price updates)
        ws_task = None
        if self.ws_client is not None:
            ws_task = asyncio.create_task(self.ws_client.run())
            ws_task.add_done_callback(self._on_ws_task_done)
            logger.info("ws_started", symbols=len(symbols))

        # Main loop (candle polling — WebSocket provides prices, REST provides candles)
        monitor_interval = min(MONITOR_INTERVAL_SECONDS, poll_seconds)
        tick_failing = False
        while self._running:
            try:
                await self._tick_all(symbols, timeframe)
                tick_failing = False
            except Exception as e:
                logger.error("tick_error", error=str(e), type=type(e).__name__)
                # Alert once per outage, not on every poll
                if self.notifier and not tick_failing:
                    await self.notifier.send_error(f"Tick error: {e}")
                tick_failing = True

            # Between candle polls, monitor prices + stop losses at a faster
            # cadence (also keeps shutdown responsive — checks _running each tick).
            remaining: float = poll_seconds
            while remaining > 0 and self._running:
                wait = min(remaining, monitor_interval)
                await asyncio.sleep(wait)
                remaining -= wait
                if self._running and remaining > 0:
                    try:
                        await self._monitor_prices(symbols)
                    except Exception as e:
                        logger.error("monitor_error", error=str(e), type=type(e).__name__)

        # Shutdown
        logger.info("live_engine_stopping")
        if self.ws_client is not None:
            self.ws_client.stop()
        if ws_task is not None:
            ws_task.cancel()
            try:
                await ws_task
            except (asyncio.CancelledError, Exception):
                pass  # Don't let WS errors block shutdown
        self._persist_state()
        await self.exchange.close()
        logger.info("live_engine_stopped")

    async def _tick_all(self, symbols: list[str], timeframe: str) -> None:
        """Single iteration — fetch candles, use WS prices or fetch tickers."""
        # Fetch candles for all symbols
        ohlcv_tasks = [self.exchange.fetch_ohlcv(sym, timeframe, limit=200) for sym in symbols]
        ohlcv_results = await asyncio.gather(*ohlcv_tasks, return_exceptions=True)

        # Resolve current prices (fresh WS prices, else REST tickers)
        tickers = await self._resolve_tickers(symbols)

        # Update equity using pre-fetched tickers (avoids redundant API calls).
        # Raw equity feeds the operator-facing history; breaker peak tracking
        # happens in _enforce_safety_rails on the transfer-immune ledger.
        equity = await self._calculate_equity(tickers)
        self.state.record_equity(equity)
        self._last_equity_record = time.monotonic()

        # Enforce safety rails continuously (drawdown breaker + daily-loss
        # limit incl. unrealized PnL). On breach, positions are flattened and
        # new entries stay blocked, so skip this tick's symbol processing.
        if await self._enforce_safety_rails(equity, tickers):
            self._persist_state()
            return

        # Operator kill-switch (dashboard writes the control file, we only
        # read): pause blocks NEW entries; stops/take-profits/exits/rails on
        # existing positions keep running. Log/notify transitions only.
        paused = read_pause(control_path_for(self.state.state_path))
        if paused != self._entries_paused:
            self._entries_paused = paused
            logger.warning("entries_paused" if paused else "entries_resumed")
            await self._notify_alert(
                "Entries PAUSED via control file" if paused else "Entries resumed"
            )

        # Process each symbol
        for sym, result in zip(symbols, ohlcv_results):
            if isinstance(result, BaseException):
                logger.warning("fetch_error", symbol=sym, error=str(result))
                continue
            # Isolate each symbol: one symbol raising must not abort the rest
            # of the batch nor skip the _persist_state below (which would drop
            # equity history and any state already mutated this tick).
            try:
                await self._tick_symbol(sym, result, tickers.get(sym))
            except Exception as e:
                logger.error(
                    "symbol_tick_error",
                    symbol=sym,
                    error=str(e),
                    type=type(e).__name__,
                )

        # Persist state after processing all symbols
        self._persist_state()

    async def _resolve_tickers(self, symbols: list[str]) -> dict[str, dict[str, Any]]:
        """Resolve current prices for all symbols.

        Prefers WebSocket prices received within ``WS_PRICE_MAX_AGE_SECONDS``;
        stale or absent WS prices fall back to a fresh REST ticker pull so the
        engine never acts on an indefinitely-cached price. Fresh WS prices are
        also synced into the paper-exchange cache for accurate fills.
        """
        ws_prices = (
            self.ws_client.fresh_prices(WS_PRICE_MAX_AGE_SECONDS)
            if self.ws_client is not None
            else {}
        )
        if ws_prices and hasattr(self.exchange, "update_prices"):
            self.exchange.update_prices(ws_prices)

        # Use fresh WS prices where available; REST-fetch only the symbols still
        # missing. A per-symbol fallback (not all-or-nothing) ensures a quiet
        # symbol that simply hasn't ticked within the staleness window still
        # gets a price, so its stop loss is never silently dropped from
        # monitoring just because another symbol ticked.
        tickers: dict[str, dict[str, Any]] = {
            sym: {"last": ws_prices[sym]} for sym in symbols if sym in ws_prices
        }
        missing = [sym for sym in symbols if sym not in tickers]
        if missing:
            ticker_results = await asyncio.gather(
                *(self.exchange.fetch_ticker(sym) for sym in missing),
                return_exceptions=True,
            )
            for sym, res in zip(missing, ticker_results):
                if isinstance(res, dict):  # skip fetch_ticker failures
                    tickers[sym] = res
        return tickers

    async def _monitor_prices(self, symbols: list[str]) -> None:
        """Between-candle monitor: refresh prices, update equity, enforce stops.

        Runs at ``MONITOR_INTERVAL_SECONDS`` so stop losses are checked against
        live prices instead of only when a new candle closes (which on a 4h
        timeframe would leave positions unguarded for hours).
        """
        tickers = await self._resolve_tickers(symbols)
        equity = await self._calculate_equity(tickers)
        # Stops are checked every monitor tick; equity is only sampled once a
        # minute so the capped history spans hours rather than minutes.
        now = time.monotonic()
        if (
            self._last_equity_record is None
            or now - self._last_equity_record >= EQUITY_RECORD_INTERVAL_SECONDS
        ):
            self.state.record_equity(equity)
            self._last_equity_record = now
        # Enforce safety rails between candles too — a 4h timeframe would
        # otherwise leave a drawdown/daily-loss breach unaddressed for hours.
        if await self._enforce_safety_rails(equity, tickers):
            self._persist_state()
            return
        for sym in symbols:
            position = self.state.positions.get(sym)
            if position is None:
                continue
            ticker = tickers.get(sym)
            price = float(ticker["last"]) if ticker and ticker.get("last") else None
            if price is None:
                continue
            # Stop first, then take profit — only check TP if the stop didn't
            # already close the position (avoids a double-sell on the same tick).
            if not await self._maybe_stop_out(sym, position, price):
                await self._maybe_take_profit(sym, position, price)
        self._persist_state()

    def _restore_state(self) -> None:
        """Load persisted state and restore real-money safety rails.

        peak_equity is the drawdown circuit-breaker baseline; the validator's
        daily PnL is the daily-loss limit's running total. Without restoring
        them a restart silently resets both.
        """
        self.state.load()
        if self.state.peak_equity:
            self.risk_manager.peak_equity = self.state.peak_equity
        if self.trade_validator is not None and hasattr(
            self.trade_validator, "restore_daily_state"
        ):
            try:
                reset_date = (
                    date.fromisoformat(self.state.daily_reset_date)
                    if self.state.daily_reset_date
                    else None
                )
            except ValueError:
                # A corrupt daily_reset_date must not crash startup and defeat
                # the crash-recovery this restore exists for; drop it so the
                # daily-loss counter re-baselines to today.
                logger.error("bad_daily_reset_date", value=self.state.daily_reset_date)
                reset_date = None
            self.trade_validator.restore_daily_state(
                self.state.daily_pnl, reset_date, self.state.daily_unrealized_baseline
            )

    def _persist_state(self) -> None:
        """Snapshot in-memory risk state into the state manager and persist.

        peak_equity (drawdown circuit breaker) and the validator's daily PnL
        must survive restarts — both are real-money safety rails.
        """
        self.state.peak_equity = self.risk_manager.peak_equity
        if self.trade_validator is not None and hasattr(self.trade_validator, "daily_state"):
            daily_pnl, reset_date, unrealized_baseline = self.trade_validator.daily_state()
            self.state.daily_pnl = daily_pnl
            self.state.daily_reset_date = reset_date.isoformat() if reset_date else None
            self.state.daily_unrealized_baseline = unrealized_baseline
        self.state.save()

    async def _notify_alert(self, message: str) -> None:
        """Send an operator alert through the notifier if one is wired."""
        if self.notifier:
            await self.notifier.send_error(message)

    def _ledger_equity(self, raw_equity: float, unrealized: float) -> float:
        """Equity series for the drawdown breaker: the bot's trading ledger.

        Raw account equity moves with external deposits/withdrawals, so a
        breaker fed on it reads a withdrawal as a phantom drawdown (force-
        flattening every position) and lets a deposit mask a real one. The
        ledger — baseline + cumulative realized PnL + current unrealized —
        moves only with trading results. The baseline latches once to
        cost-basis equity (raw minus unrealized), so ledger == raw until the
        first external transfer, and survives restarts via state.

        ponytail: a large external flow rescales the real book but not the
        ledger, so dd% stays measured against the original bankroll; rebase
        via exchange deposit/withdrawal history APIs if that ever matters.
        """
        if self.state.ledger_baseline is None:
            self.state.ledger_baseline = raw_equity - unrealized
        return self.state.ledger_baseline + self.state.cum_realized_pnl + unrealized

    async def _enforce_safety_rails(
        self, equity: float, tickers: dict[str, dict[str, Any]]
    ) -> bool:
        """Continuously enforce the drawdown breaker and daily-loss limit.

        Both rails are evaluated every tick — the breaker on the bot's ledger
        equity (``_ledger_equity``), not raw account balance — not only when an
        entry signal fires — and the daily-loss check folds in open-position
        unrealized PnL. Otherwise a position bleeding out between entries would
        breach neither rail until it was finally closed. On breach all open
        positions are flattened; new entries then stay blocked by the existing
        entry-time gates (the breaker keeps firing while drawdown persists, and
        the now-realized loss keeps the daily-loss check tripped).

        Returns True if a rail was breached (this tick's normal processing
        should be skipped).
        """
        # Unrealized PnL of open positions at current prices.
        unrealized = 0.0
        priceless_position = False
        for sym, position in self.state.positions.items():
            ticker = tickers.get(sym)
            price = float(ticker["last"]) if ticker and ticker.get("last") else None
            if price is not None:
                unrealized += position.unrealized_pnl(price)
            else:
                priceless_position = True

        # A held position with no resolvable price this tick makes `equity`
        # understate the book: _calculate_equity contributes 0 for a priceless
        # holding. Enforcing the now-continuous breaker on that collapsed equity
        # would spuriously flatten every position on a single missing tick. Skip
        # rail enforcement this tick; the next tick with prices re-evaluates.
        # Per-symbol stop-loss enforcement (which needs a real price anyway) is
        # unaffected — it runs after this guard returns.
        if priceless_position:
            logger.warning(
                "safety_rails_skipped_stale_price",
                positions=len(self.state.positions),
            )
            return False

        # The breaker runs on the transfer-immune ledger, not raw account
        # equity (see _ledger_equity). Peak tracking lives here — not in the
        # tick loops — so peak and breaker read the same series.
        ledger_equity = self._ledger_equity(equity, unrealized)
        self.state.annotate_last_equity(ledger_equity)
        self.risk_manager.update_peak_equity(ledger_equity)
        breaker = self.risk_manager.check_circuit_breaker(ledger_equity)
        daily_loss = (
            self.trade_validator.daily_loss_breached(unrealized, equity)
            if self.trade_validator is not None
            and hasattr(self.trade_validator, "daily_loss_breached")
            else False
        )
        if not breaker and not daily_loss:
            return False

        if not self.state.positions:
            return True  # rail breached but nothing to flatten

        reason = "circuit_breaker" if breaker else "daily_loss_limit"
        logger.warning(
            "safety_rail_breached",
            reason=reason,
            equity=f"{equity:,.0f}",
            ledger_equity=f"{ledger_equity:,.0f}",
            unrealized=f"{unrealized:,.0f}",
            positions=len(self.state.positions),
        )
        await self._notify_alert(
            f"SAFETY HALT ({reason}): flattening {len(self.state.positions)} "
            f"position(s), ledger={ledger_equity:,.0f}, equity={equity:,.0f}, "
            f"unrealized={unrealized:,.0f}"
        )
        for sym, position in list(self.state.positions.items()):
            ticker = tickers.get(sym)
            price = float(ticker["last"]) if ticker and ticker.get("last") else position.entry_price
            flat_signal = Signal(
                timestamp=datetime.now(UTC),
                symbol=sym,
                signal_type=SignalType.LONG_EXIT,
                price=price,
                strength=1.0,
            )
            await self._handle_exit(flat_signal, sym, position)
        return True

    def _book_realized_pnl(self, pnl: float) -> None:
        """Book realized PnL into the daily loss counter and the ledger.

        The two must always move together: the daily limit reads the counter,
        the drawdown breaker reads the transfer-immune ledger.
        """
        if self.trade_validator is not None:
            self.trade_validator.record_trade_pnl(pnl)
        self.state.cum_realized_pnl += pnl

    async def _reconcile_with_exchange(self) -> None:
        """Reconcile local position state against the exchange's real holdings.

        On startup (after a crash/restart) or after an order call returns an
        unknown outcome, the exchange is the source of truth for what we hold.
        Two divergences are dangerous on real money:

        * Orphan holding — the exchange holds a tradable base currency that
          local state has no position for (e.g. a fill whose response was lost
          before the Position was recorded). Unmanaged it carries no stop loss
          and, believing it is flat, the engine could buy more and double
          exposure. We adopt it with a synthesized stop at the current price.
        * Phantom position — local state holds a position the exchange no
          longer fully backs (e.g. recorded then sold out-of-band). Selling the
          full tracked size would over-sell; we drop it (nothing held) or
          shrink it to the real amount.

        Each adjustment emits a warning notification so the operator is alerted.
        """
        try:
            # Total, not free: a quantity locked in a resting order is still
            # held, and reading it as unheld would drop a live position as a
            # phantom and let the engine buy the same coin again.
            balance = await self.exchange.get_total_balance()
        except Exception as e:
            logger.error("reconcile_balance_failed", error=str(e))
            return

        tradable = set(self.strategy.symbols)

        # 1) Adopt orphan holdings the exchange reports but we don't track.
        for symbol in tradable:
            if symbol in self.state.positions:
                continue
            currency = symbol.split("/")[0]
            qty = float(balance.get(currency, 0.0))
            if qty <= 0:
                continue
            try:
                ticker = await self.exchange.fetch_ticker(symbol)
                price = float(ticker["last"])
            except Exception as e:
                logger.error("reconcile_price_failed", symbol=symbol, error=str(e))
                continue
            stop_loss = self.risk_manager.calculate_stop_loss(price)
            take_profit = self.risk_manager.calculate_take_profit(price)
            self.state.positions[symbol] = Position(
                symbol=symbol,
                side=PositionSide.LONG,
                size=qty,
                entry_price=price,
                entry_time=datetime.now(UTC),
                stop_loss=stop_loss,
                take_profit=take_profit,
            )
            # Unknown real entry fee — record 0 so exit PnL doesn't subtract a
            # fee we never observed.
            self.state.entry_fees.setdefault(symbol, 0.0)
            logger.warning(
                "reconcile_adopted_orphan",
                symbol=symbol,
                size=f"{qty:.8f}",
                price=f"{price:,.0f}",
                stop_loss=f"{stop_loss:,.0f}",
            )
            await self._notify_alert(
                f"RECONCILE: adopted orphan {symbol} qty={qty:.8f} "
                f"@ ~{price:,.0f}, stop={stop_loss:,.0f}"
            )

        # 2) Reconcile tracked positions against the real held amount.
        for symbol in list(self.state.positions.keys()):
            currency = symbol.split("/")[0]
            held = float(balance.get(currency, 0.0))
            position = self.state.positions[symbol]
            if held >= position.size * 0.99:
                continue  # exchange backs the tracked size (dust tolerance)

            # The missing size left out-of-band, so its PnL was never booked.
            # Estimate it at the current market price — leaving it unbooked
            # permanently skews the ledger the drawdown breaker reads. If the
            # price is unreachable, fall back to the entry price so at least
            # the entry fee is settled.
            try:
                ticker = await self.exchange.fetch_ticker(symbol)
                mark = float(ticker["last"])
                mark_note = "market-price estimate"
            except Exception as e:
                logger.error("reconcile_price_failed", symbol=symbol, error=str(e))
                mark = position.entry_price
                mark_note = "price unavailable, fee only"

            if held <= position.size * 0.01:
                # Exchange holds essentially nothing — phantom position.
                est_pnl = (mark - position.entry_price) * position.size - self.state.entry_fees.get(
                    symbol, 0.0
                )
                self._book_realized_pnl(est_pnl)
                del self.state.positions[symbol]
                self.state.entry_fees.pop(symbol, None)
                logger.warning(
                    "reconcile_dropped_phantom",
                    symbol=symbol,
                    local_size=f"{position.size:.8f}",
                    held=f"{held:.8f}",
                    est_pnl=f"{est_pnl:,.0f}",
                    basis=mark_note,
                )
                await self._notify_alert(
                    f"RECONCILE: dropped phantom {symbol} "
                    f"(local={position.size:.8f}, exchange={held:.8f}), "
                    f"est_pnl={est_pnl:,.0f} KRW ({mark_note})"
                )
            else:
                # Exchange holds less than tracked — shrink to avoid over-sell.
                old_size = position.size
                sold = old_size - held
                # Entry fee is charged pro rata, mirroring a partial exit.
                entry_fee_total = self.state.entry_fees.get(symbol, 0.0)
                entry_fee = entry_fee_total * (sold / old_size)
                est_pnl = (mark - position.entry_price) * sold - entry_fee
                self._book_realized_pnl(est_pnl)
                self.state.entry_fees[symbol] = entry_fee_total - entry_fee
                position.size = held
                logger.warning(
                    "reconcile_shrank_position",
                    symbol=symbol,
                    local_size=f"{old_size:.8f}",
                    held=f"{held:.8f}",
                    est_pnl=f"{est_pnl:,.0f}",
                    basis=mark_note,
                )
                await self._notify_alert(
                    f"RECONCILE: shrank {symbol} {old_size:.8f}->{held:.8f}, "
                    f"est_pnl={est_pnl:,.0f} KRW ({mark_note})"
                )

    async def _tick_symbol(
        self, symbol: str, df: pd.DataFrame, ticker: dict[str, Any] | None = None
    ) -> None:
        """Process a single symbol's candle data."""
        if df.empty or len(df) < 2:
            return

        confirmed_df = df.iloc[:-1].copy()
        confirmed_ts = confirmed_df.index[-1].to_pydatetime()

        # Check if we've already processed this candle for this symbol.
        last_ts = self._last_candle_ts.get(symbol)
        is_new_candle = last_ts is None or confirmed_ts > last_ts

        # A restart exit re-eval lets the exit path run once on an already-seen
        # candle (a position held across restart whose strategy wants out).
        restart_exit = symbol in self._pending_restart_exit
        self._pending_restart_exit.discard(symbol)  # one-shot
        if not is_new_candle and not restart_exit:
            return

        if is_new_candle:
            self._last_candle_ts[symbol] = confirmed_ts

        logger.debug(
            "new_candle",
            symbol=symbol,
            timestamp=str(confirmed_ts),
            close=f"{confirmed_df['close'].iloc[-1]:,.0f}",
        )

        # Compute indicators
        confirmed_df = self.strategy.indicators(confirmed_df)

        # Use pre-fetched ticker or fallback to incomplete candle close
        # (incomplete candle close is the best real-time estimate when ticker unavailable)
        ticker_price = ticker.get("last") if ticker else None
        current_price = float(ticker_price) if ticker_price else float(df["close"].iloc[-1])

        # Check stop loss first, then strategy exit signals
        position = self.state.positions.get(symbol)
        stopped = False
        if position is not None:
            stopped = await self._maybe_stop_out(symbol, position, current_price)
            if not stopped:
                stopped = await self._maybe_take_profit(symbol, position, current_price)
            if not stopped:
                exit_signal = self.strategy.should_exit(confirmed_df, symbol, position)
                if exit_signal:
                    await self._handle_exit(exit_signal, symbol, position)

        # Check entry signals (a held symbol only re-enters when pyramiding
        # allows another tranche). Entries are gated to genuinely new candles
        # so a restart exit re-eval never opens a position on a candle that
        # closed before the bot came back up, to the operator kill-switch
        # (control file, refreshed in _tick_all), and to the candle not having
        # just stopped out — the backtest blocks that re-entry too, so allowing
        # it here would trade a setup the walk-forward never vetted.
        if (
            is_new_candle
            and not self._entries_paused
            and not stopped
            and await self._entry_allowed(symbol)
        ):
            # An add must not re-pin the strategy's entry anchor, or trailing
            # exits would restart from the add's candle.
            anchor = (
                snapshot_entry_anchor(self.strategy, symbol)
                if symbol in self.state.positions
                else None
            )
            entry_signal = self.strategy.should_entry(confirmed_df, symbol)
            if entry_signal:
                await self._handle_entry(entry_signal, symbol, current_price)
            # `is not None`, not truthiness: an empty snapshot means "held but
            # nothing cached" (the state right after a restart), which restore
            # must honour by dropping what should_entry just pinned.
            if anchor is not None:
                restore_entry_anchor(self.strategy, symbol, anchor)

    async def _entry_allowed(self, symbol: str) -> bool:
        """Whether an entry signal may be evaluated for ``symbol``.

        A flat symbol always qualifies; a held one only when pyramiding is
        configured and free cash clears the minimum tranche. Same gate as the
        backtest engine (see risk.pyramiding).
        """
        position = self.state.positions.get(symbol)
        if position is None:
            return True
        if not self.config.pyramiding.enabled:
            return False  # pyramiding off — skip the balance round-trip
        balance = await self.exchange.get_balance()
        equity = await self._calculate_equity(balance=balance)
        return can_add_tranche(
            position, float(balance.get("KRW", 0.0)), equity, self.config.pyramiding
        )

    def _exit_backoff_active(self, symbol: str) -> bool:
        """True while a failed exit for ``symbol`` is still backing off.

        The monitor re-checks stops every 10s, so without this a sell the
        exchange keeps rejecting would re-order, reconcile and notify on every
        tick. Expired windows are dropped as they are read.
        """
        until = self._exit_retry_after.get(symbol)
        if until is None:
            return False
        if time.monotonic() >= until:
            del self._exit_retry_after[symbol]
            return False
        logger.debug("exit_retry_backoff", symbol=symbol)
        return True

    async def _maybe_stop_out(self, symbol: str, position: Position, current_price: float) -> bool:
        """Close the position if ``current_price`` breached its stop loss.

        Returns True if the stop fired and the position was closed. Shared by
        the candle path (``_tick_symbol``) and the between-candle monitor so
        stops are enforced in real time, not only at candle close.
        """
        if not position.stop_loss or current_price > position.stop_loss:
            return False
        if self._exit_backoff_active(symbol):
            return False

        logger.info(
            "stop_loss_triggered",
            symbol=symbol,
            current_price=f"{current_price:,.0f}",
            stop_loss=f"{position.stop_loss:,.0f}",
        )
        stop_signal = Signal(
            timestamp=datetime.now(UTC),
            symbol=symbol,
            signal_type=SignalType.LONG_EXIT,
            price=current_price,
            strength=1.0,
        )
        await self._handle_exit(stop_signal, symbol, position)
        if symbol not in self.state.positions:
            if self.notifier:
                await self.notifier.send_signal(
                    f"STOP LOSS {symbol}: price={current_price:,.0f}, "
                    f"stop={position.stop_loss:,.0f}"
                )
            return True
        logger.error("stop_loss_exit_failed", symbol=symbol)
        return False

    async def _maybe_take_profit(
        self, symbol: str, position: Position, current_price: float
    ) -> bool:
        """Close the position if ``current_price`` reached its take profit.

        Returns True if the target fired and the position was closed. Sibling of
        ``_maybe_stop_out``; runs in the same pre-entry exit block on both the
        candle path (``_tick_symbol``) and the between-candle monitor so the
        target is honored in real time, not only at candle close.
        """
        if not position.take_profit or current_price < position.take_profit:
            return False
        if self._exit_backoff_active(symbol):
            return False

        logger.info(
            "take_profit_triggered",
            symbol=symbol,
            current_price=f"{current_price:,.0f}",
            take_profit=f"{position.take_profit:,.0f}",
        )
        tp_signal = Signal(
            timestamp=datetime.now(UTC),
            symbol=symbol,
            signal_type=SignalType.LONG_EXIT,
            price=current_price,
            strength=1.0,
        )
        await self._handle_exit(tp_signal, symbol, position)
        if symbol not in self.state.positions:
            if self.notifier:
                await self.notifier.send_signal(
                    f"TAKE PROFIT {symbol}: price={current_price:,.0f}, "
                    f"target={position.take_profit:,.0f}"
                )
            return True
        logger.error("take_profit_exit_failed", symbol=symbol)
        return False

    async def _handle_entry(self, signal_obj: Signal, symbol: str, current_price: float) -> None:
        """Process an entry signal."""
        balance = await self.exchange.get_balance()
        cash = balance.get("KRW", 0)
        # Mark every open position to market so the risk gate (drawdown circuit
        # breaker / peak equity) and the sizer judge the SAME equity — matching
        # the backtest, which marks all positions. Without out_prices, positions
        # other than `symbol` fall back to entry_price (cost basis) in
        # PortfolioState.equity and the breaker goes blind to unrealized losses.
        prices: dict[str, float] = {}
        equity = await self._calculate_equity(balance=balance, out_prices=prices)
        prices[symbol] = current_price

        # Validate with risk manager using mark-to-market equity. The
        # validator re-runs the drawdown breaker internally, so hand it the
        # same transfer-immune ledger the safety rails use (_ledger_equity):
        # ledger cash = ledger equity minus marked position value, so
        # PortfolioState.equity(prices) reproduces the ledger. Raw cash would
        # let an external deposit/withdrawal skew peak tracking between rail
        # ticks. Sizing below still uses raw equity/cash — the spendable
        # budget is real money regardless of ledger accounting.
        from tradingbot.core.models import PortfolioState

        unrealized = sum(
            (prices.get(p.symbol, p.entry_price) - p.entry_price) * p.size
            for p in self.state.positions.values()
        )
        marked_value = sum(
            prices.get(p.symbol, p.entry_price) * p.size for p in self.state.positions.values()
        )
        ledger_cash = self._ledger_equity(equity, unrealized) - marked_value
        portfolio = PortfolioState(
            timestamp=datetime.now(UTC),
            cash=ledger_cash,
            positions=list(self.state.positions.values()),
        )
        if not self.risk_manager.validate_signal(signal_obj, portfolio, prices):
            logger.info("signal_rejected_by_risk_manager", symbol=symbol)
            return

        # Estimate fill price with slippage for conservative sizing. Sizing uses
        # this pre-order estimate; after the real fill only the stop loss is
        # recalculated from the actual price (below), not the quantity — so
        # realized risk can drift slightly from risk_per_trade_pct when the fill
        # deviates from the estimate. Accepted: re-sizing a filled market order
        # would require cancel/replace round-trips.
        slippage_pct = getattr(self.exchange, "_slippage_pct", 0.001)
        expected_price = current_price * (1 + slippage_pct)

        # Calculate position size using expected fill price. A pyramiding add
        # tops the position up to the cap, so the value already held counts
        # against it (see calculate_position_size).
        stop_loss = self.risk_manager.calculate_stop_loss(expected_price)
        held = self.state.positions.get(symbol)
        existing_value = held.size * expected_price if held is not None else 0.0
        quantity = self.risk_manager.calculate_position_size(
            expected_price, stop_loss, equity, existing_value
        )
        # ML sizing; the [0,1] clamp keeps strength from breaching the cap
        quantity = quantity * max(0.0, min(1.0, signal_obj.strength))

        # Clamp to spendable KRW (fee-inclusive) so an order sized on total
        # mark-to-market equity can't exceed free cash — mirrors backtest
        # _execute_buy / paper truncation and keeps live reproducible (a real
        # exchange rejects an over-budget order rather than truncating).
        fee_rate = getattr(self.exchange, "_fee_rate", 0.0005)
        if expected_price > 0:
            max_affordable = cash / (expected_price * (1 + fee_rate))
            if quantity > max_affordable:
                logger.warning(
                    "entry_size_clamped_to_cash",
                    symbol=symbol,
                    requested=f"{quantity:.8f}",
                    affordable=f"{max_affordable:.8f}",
                    cash=f"{cash:,.0f}",
                )
                quantity = max_affordable
        if quantity <= 0:
            return

        # Below the exchange minimum the order is rejected, and the rejection
        # path (reconcile + operator alert) would repeat on every signal.
        order_value = quantity * expected_price
        if order_value < MIN_ORDER_VALUE_KRW:
            logger.info(
                "entry_skipped_below_min_order",
                symbol=symbol,
                value=f"{order_value:,.0f}",
                minimum=f"{MIN_ORDER_VALUE_KRW:,.0f}",
            )
            return

        # Pre-trade validation with expected fill price
        if self.trade_validator is not None:
            if not self.trade_validator.validate_all(quantity, expected_price, equity):
                logger.info("signal_rejected_by_validator", symbol=symbol)
                return

        # Execute order (via OrderManager if available, else direct).
        # A raised exception means the outcome is unknown: the order may have
        # executed before the response was lost. Reconcile so any resulting
        # holding is adopted with a stop instead of becoming an unmanaged
        # orphan, then bail out of this entry.
        try:
            if self.order_manager is not None:
                order = await self.order_manager.submit_and_wait(
                    symbol=symbol,
                    side=OrderSide.BUY,
                    order_type=OrderType.MARKET,
                    quantity=quantity,
                    price=expected_price,
                )
            else:
                order = await self.exchange.create_order(
                    symbol=symbol,
                    side=OrderSide.BUY,
                    order_type=OrderType.MARKET,
                    quantity=quantity,
                    price=expected_price,
                )
        except Exception as e:
            logger.error("entry_order_failed", symbol=symbol, error=str(e))
            await self._reconcile_with_exchange()
            await self._notify_alert(f"Entry order failed {symbol}: {e}")
            return

        if _order_has_fill(order):
            if self.trade_validator is not None:
                self.trade_validator.record_order()

            actual_price = order.filled_price or current_price
            position = self.state.positions.get(symbol)
            if position is not None:
                # Pyramiding add: blend into the open position (entry_time stays
                # at the first entry, which trailing exits anchor on).
                position.add_tranche(actual_price, order.quantity)
                # Track entry fee for accurate PnL on exit — cumulative here
                self.state.entry_fees[symbol] = self.state.entry_fees.get(symbol, 0) + (
                    order.fee or 0
                )
            else:
                position = Position(
                    symbol=symbol,
                    side=PositionSide.LONG,
                    size=order.quantity,
                    entry_price=actual_price,
                    entry_time=datetime.now(UTC),
                )
                self.state.positions[symbol] = position
                self.state.entry_fees[symbol] = order.fee or 0
            # Rails are derived from the position's (possibly blended) average
            position.stop_loss = self.risk_manager.calculate_stop_loss(position.entry_price)
            position.take_profit = self.risk_manager.calculate_take_profit(position.entry_price)

            logger.info(
                "position_opened" if position.adds == 0 else "position_added",
                symbol=symbol,
                quantity=f"{order.quantity:.8f}",
                price=f"{order.filled_price:,.0f}" if order.filled_price else "N/A",
                adds=position.adds,
            )
            if self.notifier:
                action = "BUY" if position.adds == 0 else f"ADD #{position.adds}"
                await self.notifier.send_signal(
                    f"{action} {symbol}: qty={order.quantity:.8f}, price={order.filled_price:,.0f}"
                )
        else:
            # Order came back without a confirmed fill — e.g. a market order
            # that timed out as PENDING because every status poll errored, or
            # an unexpected cancel. The real outcome is unknown, so reconcile
            # (same as the exception path): a fill we failed to observe is
            # adopted with a stop instead of becoming an unmanaged orphan the
            # engine believes it doesn't hold.
            logger.warning("entry_order_unconfirmed", symbol=symbol, status=order.status.value)
            await self._reconcile_with_exchange()
            await self._notify_alert(
                f"Entry order unconfirmed {symbol} (status={order.status.value}) — reconciled"
            )

    async def _handle_exit(self, signal_obj: Signal, symbol: str, position: Position) -> None:
        """Process an exit signal."""
        # A raised exception means the outcome is unknown: the sell may have
        # executed before the response was lost. Reconcile so local state
        # matches the exchange (position dropped if sold, kept if not).
        try:
            if self.order_manager is not None:
                order = await self.order_manager.submit_and_wait(
                    symbol=symbol,
                    side=OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    quantity=position.size,
                )
            else:
                order = await self.exchange.create_order(
                    symbol=symbol,
                    side=OrderSide.SELL,
                    order_type=OrderType.MARKET,
                    quantity=position.size,
                )
        except Exception as e:
            logger.error("exit_order_failed", symbol=symbol, error=str(e))
            self._exit_retry_after[symbol] = time.monotonic() + EXIT_RETRY_BACKOFF_SECONDS
            await self._reconcile_with_exchange()
            await self._notify_alert(f"Exit order failed {symbol}: {e}")
            return

        if _order_has_fill(order):
            self._exit_retry_after.pop(symbol, None)
            if self.trade_validator is not None:
                self.trade_validator.record_order()

            # Signal.price is the price the exit was decided at — a far better
            # fallback than 0, which would book the position as a total loss.
            fill_price = order.filled_price or signal_obj.price
            exit_fee = order.fee or 0
            # A market sell can fill less than requested on thin liquidity.
            # Settle PnL on the quantity actually sold and keep any unsold
            # remainder as a managed position (it retains its stop) instead of
            # deleting the whole position and orphaning the residual.
            sold_qty = min(order.quantity, position.size) if order.quantity > 0 else position.size
            fully_closed = sold_qty >= position.size - 1e-12

            entry_fee_total = self.state.entry_fees.get(symbol, 0)
            entry_fee = (
                entry_fee_total if fully_closed else entry_fee_total * (sold_qty / position.size)
            )
            pnl = (fill_price - position.entry_price) * sold_qty - entry_fee - exit_fee

            self._book_realized_pnl(pnl)

            if fully_closed:
                self.state.entry_fees.pop(symbol, None)
                del self.state.positions[symbol]
            else:
                self.state.entry_fees[symbol] = entry_fee_total - entry_fee
                position.size -= sold_qty
                logger.warning(
                    "exit_partial_fill",
                    symbol=symbol,
                    sold=f"{sold_qty:.8f}",
                    remaining=f"{position.size:.8f}",
                )
            logger.info(
                "position_closed" if fully_closed else "position_reduced",
                symbol=symbol,
                entry=f"{position.entry_price:,.0f}",
                exit=f"{fill_price:,.0f}",
                pnl=f"{pnl:,.0f}",
            )
            if self.notifier:
                await self.notifier.send_signal(
                    f"SELL {symbol}: price={fill_price:,.0f}, PnL={pnl:,.0f} KRW"
                )
        else:
            # Sell came back without a confirmed fill (timed out as PENDING on
            # errored polls, or an unexpected cancel). We don't know if it
            # executed, so reconcile: if it did sell, the now-phantom position
            # is dropped/shrunk to the real held amount; if it didn't, the
            # position is kept and retried next tick.
            logger.warning("exit_order_unconfirmed", symbol=symbol, status=order.status.value)
            self._exit_retry_after[symbol] = time.monotonic() + EXIT_RETRY_BACKOFF_SECONDS
            await self._reconcile_with_exchange()
            await self._notify_alert(
                f"Exit order unconfirmed {symbol} (status={order.status.value}) — reconciled"
            )

    async def _calculate_equity(
        self,
        cached_tickers: dict[str, dict[str, Any]] | None = None,
        balance: dict[str, float] | None = None,
        out_prices: dict[str, float] | None = None,
    ) -> float:
        """Calculate total equity from managed holdings.

        Equity is scoped to the bot's tradeable universe — the configured
        strategy symbols plus any open positions. Untraded balances (coins the
        user holds outside this bot) are ignored so they neither inflate the
        risk/sizing budget nor cost a per-tick ``fetch_ticker`` call. This
        mirrors the backtest engine, which only values managed positions + cash.

        Uses cached_tickers/balance if provided to avoid redundant API calls.
        If out_prices is given, it is populated with {symbol: last_price} for
        each priced holding so callers (e.g. the entry risk gate) can mark every
        open position to market instead of falling back to cost basis.
        """
        if balance is None:
            balance = await self.exchange.get_balance()
        tradeable = set(self.strategy.symbols) | set(self.state.positions)
        equity = balance.get("KRW", 0)
        for currency, qty in balance.items():
            if currency == "KRW":
                continue
            symbol = f"{currency}/KRW"
            if symbol not in tradeable:
                continue  # untraded holding — outside the bot's managed universe
            # Use cached ticker if available, otherwise fetch
            ticker = (cached_tickers or {}).get(symbol)
            if ticker:
                price = ticker.get("last")
                if price:
                    equity += float(price) * qty
                    if out_prices is not None:
                        out_prices[symbol] = float(price)
            else:
                try:
                    fetched = await self.exchange.fetch_ticker(symbol)
                    equity += fetched["last"] * qty
                    if out_prices is not None:
                        out_prices[symbol] = float(fetched["last"])
                except Exception:
                    pass
        return equity

    @staticmethod
    def _on_ws_task_done(task: asyncio.Task[None]) -> None:
        """Log unexpected WebSocket task failures."""
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("ws_task_failed", error=str(exc), type=type(exc).__name__)

    def _request_stop(self) -> None:
        """Handle shutdown signal."""
        logger.info("shutdown_requested")
        self._running = False
