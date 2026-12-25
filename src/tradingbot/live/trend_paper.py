"""Paper-only daily trend portfolio across eight KRW coins.

Once per closed UTC day: score each coin by how many Donchian lookbacks are in
an uptrend, scale by volatility, and rebalance a simulated account. Never
places orders and needs no API keys — candles are public data.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import structlog

from tradingbot.config import BacktestConfig, ExchangeConfig
from tradingbot.data.fetcher import DataFetcher
from tradingbot.live.engine import MIN_ORDER_VALUE_KRW
from tradingbot.notifications.telegram import TelegramNotifier
from tradingbot.utils.io import atomic_write_json

logger = structlog.get_logger()

COINS = ("BTC", "ETH", "XRP", "SOL", "DOGE", "ADA", "AVAX", "LINK")
SYMBOLS = tuple(f"{coin}/KRW" for coin in COINS)
# Fixed before looking at results (2026-12-25 research) — retuning these on the
# same history would only overfit.
LOOKBACK_DAYS = (10, 20, 30, 60, 90, 150)
VOL_DAYS = 60
VOL_TARGET = 0.6
MAX_VOL_SCALE = 1.5
MIN_LISTED_DAYS = 30
REBALANCE_BAND = 0.2  # ignore weight drift within 20% of target
# Trend state is path dependent, so the start is fixed instead of rolling.
HISTORY_START = datetime(2023, 1, 1, tzinfo=UTC)
# The live bot shares this IP's Upbit rate limit and trades at 00:00 UTC, so
# start after it is done, fetch slowly, and back off after a failure.
START_DELAY = pd.Timedelta(minutes=5)
REQUESTS_PER_SEC = 2
POLL_SECONDS = 60
RETRY_SECONDS = 600


def _uptrend(close: pd.Series, days: int) -> np.ndarray:
    """1.0 while in a trend: enter on a ``days`` closing high, exit below the
    highest channel midpoint seen since entry."""
    high = close.rolling(days).max().to_numpy()
    mid = (high + close.rolling(days).min().to_numpy()) / 2
    price = close.to_numpy()
    state = np.zeros(len(price))
    on, trail = False, 0.0
    for i in range(len(price)):
        if np.isnan(high[i]):
            continue
        if on:
            trail = max(trail, mid[i])
            on = price[i] > trail
        elif price[i] >= high[i]:
            on, trail = True, mid[i]
        state[i] = on
    return state


def target_weights(closes: pd.DataFrame) -> pd.DataFrame:
    """Portfolio weight per coin, decided at each daily close (past data only)."""
    score = pd.DataFrame(
        {c: sum(_uptrend(closes[c], n) for n in LOOKBACK_DAYS) for c in closes}, index=closes.index
    ) / len(LOOKBACK_DAYS)
    vol = closes.pct_change(fill_method=None).rolling(VOL_DAYS).std() * 365**0.5
    listed = closes.shift(MIN_LISTED_DAYS).notna()
    scale = (VOL_TARGET / vol).clip(upper=MAX_VOL_SCALE)
    weights: pd.DataFrame = (score * scale).where(listed).div(listed.sum(axis=1), axis=0)
    return weights.fillna(0.0)


def rebalance(
    cash: float,
    holdings: dict[str, float],
    prices: dict[str, float],
    weights: dict[str, float],
    fee_rate: float,
    slippage_pct: float,
) -> tuple[float, dict[str, float], list[dict[str, Any]]]:
    """Simulate market orders toward ``weights``; returns (cash, holdings, trades)."""
    equity = cash + sum(qty * prices[s] for s, qty in holdings.items())
    now = {s: holdings.get(s, 0.0) * prices[s] / equity for s in weights}
    new = {
        s: w if (w == 0) != (now[s] == 0) or abs(w - now[s]) > REBALANCE_BAND * w else now[s]
        for s, w in weights.items()
    }
    total = max(1.0, sum(new.values()))  # spot account: no leverage
    delta = {s: (new[s] / total - now[s]) * equity for s in weights}
    delta = {s: d for s, d in delta.items() if abs(d) >= MIN_ORDER_VALUE_KRW}

    holdings = dict(holdings)
    trades: list[dict[str, Any]] = []
    for s, d in delta.items():
        if d < 0:
            qty = holdings[s] if new[s] == 0 else -d / prices[s]
            price = prices[s] * (1 - slippage_pct)
            cash += qty * price * (1 - fee_rate)
            holdings[s] -= qty
            if holdings[s] <= 0:
                del holdings[s]
            trades.append({"symbol": s, "side": "sell", "quantity": qty, "price": price})
    buys = {s: d for s, d in delta.items() if d > 0}
    # Costs can leave slightly less cash than the targets need
    fill = min(1.0, cash / (sum(buys.values()) * (1 + fee_rate))) if buys else 0.0
    for s, d in buys.items():
        price = prices[s] * (1 + slippage_pct)
        qty = d * fill / price
        cash -= d * fill * (1 + fee_rate)
        holdings[s] = holdings.get(s, 0.0) + qty
        trades.append({"symbol": s, "side": "buy", "quantity": qty, "price": price})
    return max(cash, 0.0), holdings, trades


def run_day(
    state: dict[str, Any], candles: dict[str, pd.DataFrame], today: pd.Timestamp, bt: BacktestConfig
) -> str:
    """Rebalance ``state`` in place on the last closed day; returns a summary."""
    closed = pd.DataFrame({s: df["close"] for s, df in candles.items()})
    closed = closed[closed.index < today]
    # A missing coin would read as "sell everything", so refuse and retry
    yesterday = today - pd.Timedelta(days=1)
    if closed.empty or closed.index[-1] != yesterday or closed.iloc[-1].isna().any():
        raise RuntimeError(f"daily candle for {yesterday.date()} is not complete yet")
    prices = {s: float(df["close"].iloc[-1]) for s, df in candles.items()}
    weights = {str(s): float(w) for s, w in target_weights(closed).iloc[-1].items()}
    state["cash"], state["holdings"], trades = rebalance(
        state["cash"], state["holdings"], prices, weights, bt.fee_rate, bt.slippage_pct
    )
    values = {s: q * prices[s] for s, q in state["holdings"].items()}
    equity = state["cash"] + sum(values.values())
    date = str(today.date())
    state["trades"] += [{"date": date, **t} for t in trades]
    state["history"].append({"date": date, "equity": equity, "targets": weights})
    state["last_date"] = date

    lines = [
        f"[모의투자] 추세 포트폴리오 {date}",
        f"평가액 {equity:,.0f}원 ({equity / state['initial_balance'] - 1:+.2%})",
        f"현금 {state['cash'] / equity:.0%}"
        + "".join(f", {s.split('/')[0]} {v / equity:.0%}" for s, v in values.items()),
    ]
    lines += [
        f"{'매수' if t['side'] == 'buy' else '매도'} {t['symbol']} "
        f"{t['quantity'] * t['price']:,.0f}원 @ {t['price']:,.0f}"
        for t in trades
    ] or ["오늘 거래 없음"]
    return "\n".join(lines)


def run(state_path: Path, balance: float, bt: BacktestConfig, notifier: TelegramNotifier) -> None:
    """Check every minute; act once per UTC day (09:05 KST), retrying on failure."""
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {"initial_balance": balance, "cash": balance, "holdings": {}, "last_date": None}
        state |= {"history": [], "trades": []}
    fetcher = DataFetcher(ExchangeConfig(rate_limit_per_sec=REQUESTS_PER_SEC))
    alerted: str | None = None
    while True:
        today = (pd.Timestamp.now(tz="UTC") - START_DELAY).floor("D")
        date, wait = str(today.date()), POLL_SECONDS
        if state["last_date"] != date:
            try:
                candles = {s: fetcher.fetch_ohlcv(s, "1d", since=HISTORY_START) for s in SYMBOLS}
                done = copy.deepcopy(state)
                summary = run_day(done, candles, today, bt)
                done["saved_at"] = datetime.now(UTC).isoformat()
                atomic_write_json(state_path, done, fsync=True)
                state = done  # only a saved day counts as done
                logger.info("trend_paper_day", summary=summary)
                asyncio.run(notifier.send_signal(summary))
            except Exception as e:
                logger.error("trend_paper_error", error=str(e), type=type(e).__name__)
                if alerted != date:  # once per day while the problem lasts
                    asyncio.run(notifier.send_error(f"[모의투자] {e}"))
                    alerted = date
                wait = RETRY_SECONDS
        time.sleep(wait)
