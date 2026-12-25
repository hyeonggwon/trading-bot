"""Tests for the paper-only daily trend portfolio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tradingbot.config import BacktestConfig
from tradingbot.live import trend_paper as tp

FEE, SLIP = 0.0005, 0.001


def _closes(days: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    idx = pd.date_range("2025-01-01", periods=days, freq="D", tz="UTC")
    steps = rng.normal(0.001, 0.04, (days, len(tp.SYMBOLS)))
    return pd.DataFrame(1_000_000 * np.exp(steps.cumsum(axis=0)), idx, list(tp.SYMBOLS))


def test_weights_never_use_future_data():
    closes = _closes()
    full = tp.target_weights(closes)
    for cut in (200, 301, 399):
        pd.testing.assert_series_equal(tp.target_weights(closes[:cut]).iloc[-1], full.iloc[cut - 1])


def test_uptrend_enters_on_high_and_exits_below_ratcheted_midpoint():
    close = pd.Series([10, 10, 11, 12, 20, 17, 13, 12.0])
    # 3-day midpoints: -, -, 10.5, 11, 15.5, 16, 16.5, 14.5; trail ratchets to 16.5
    assert tp._uptrend(close, 3).tolist() == [0, 0, 1, 1, 1, 1, 0, 0]


def test_new_listing_gets_no_weight_until_seasoned():
    closes = _closes()
    closes.iloc[:380, 0] = np.nan
    assert (tp.target_weights(closes).iloc[:, 0] == 0).all()


def test_buy_costs_and_sell_all_round_trip():
    prices, w = {"A": 100.0, "B": 50.0}, {"A": 0.5, "B": 0.25}
    cash, held, trades = tp.rebalance(1_000_000, {}, prices, w, FEE, SLIP)
    assert cash == pytest.approx(1_000_000 - 750_000 * (1 + FEE))
    assert held["A"] == pytest.approx(500_000 / (100 * (1 + SLIP)))
    assert [t["side"] for t in trades] == ["buy", "buy"]

    cash, held, _ = tp.rebalance(cash, held, prices, {"A": 0.0, "B": 0.0}, FEE, SLIP)
    assert held == {}
    assert cash == pytest.approx(1_000_000 - 750_000 * 2 * (FEE + SLIP), rel=1e-5)


def test_small_drift_is_ignored_and_large_drift_trades():
    prices = {"A": 100.0}
    held = {"A": 5_500.0}  # 55% of a 1M account
    _, _, trades = tp.rebalance(450_000, held, prices, {"A": 0.5}, FEE, SLIP)
    assert trades == []
    _, _, trades = tp.rebalance(450_000, held, prices, {"A": 0.4}, FEE, SLIP)
    assert trades[0]["side"] == "sell"
    assert trades[0]["quantity"] == pytest.approx(1_500)


def test_never_spends_more_than_the_account_holds():
    prices, w = {"A": 100.0, "B": 50.0}, {"A": 0.9, "B": 0.6}
    cash, held, _ = tp.rebalance(1_000_000, {}, prices, w, FEE, SLIP)
    assert 0 <= cash < 1
    assert held["A"] * 100 / (held["B"] * 50) == pytest.approx(1.5)


class TestRunDay:
    @staticmethod
    def _state():
        base = {"initial_balance": 2_250_000, "cash": 2_250_000, "holdings": {}}
        return base | {"last_date": None, "history": [], "trades": []}

    def test_records_day_and_reports(self):
        closes = _closes()
        candles = {s: closes[[s]].set_axis(["close"], axis=1) for s in closes}
        state, today = self._state(), closes.index[-1]
        summary = tp.run_day(state, candles, today, BacktestConfig())
        assert state["last_date"] == str(today.date())
        # Decided on yesterday's close, not on the still-open candle
        expected = tp.target_weights(closes[:-1]).iloc[-1].to_dict()
        assert state["history"][-1]["targets"] == expected
        assert "[모의투자]" in summary

    def test_missing_candle_refuses_instead_of_selling(self):
        closes = _closes()
        candles = {s: closes[[s]].set_axis(["close"], axis=1) for s in closes}
        candles["ETH/KRW"] = candles["ETH/KRW"][:-2]
        state = self._state()
        with pytest.raises(RuntimeError, match="not complete"):
            tp.run_day(state, candles, closes.index[-1], BacktestConfig())
        assert state == self._state()


def test_loop_acts_once_per_day_and_resumes_from_file(tmp_path, monkeypatch):
    closes = _closes()
    clock = {"now": closes.index[-2] + pd.Timedelta(hours=12)}
    calls = {"n": 0}

    class Feed:
        def __init__(self, config):
            assert config.rate_limit_per_sec <= 2  # the live bot shares the IP limit

        def fetch_ohlcv(self, symbol, timeframe, since):
            calls["n"] += 1
            if calls["n"] == 3:
                raise ConnectionError("down")
            return closes.loc[: clock["now"], [symbol]].set_axis(["close"], axis=1)

    class Notifier:
        def __init__(self):
            self.signals, self.errors = [], []

        async def send_signal(self, m):
            self.signals.append(m)

        async def send_error(self, m):
            self.errors.append(m)

    class StopLoopError(Exception):
        pass

    def fake_sleep(_):
        clock["now"] += pd.Timedelta(hours=1)
        if clock["now"] >= closes.index[-1] + pd.Timedelta(hours=6):
            raise StopLoopError

    monkeypatch.setattr(tp, "DataFetcher", Feed)
    monkeypatch.setattr(tp.time, "sleep", fake_sleep)
    monkeypatch.setattr(tp.pd.Timestamp, "now", lambda tz: clock["now"], raising=False)
    path, notifier = tmp_path / "s.json", Notifier()
    with pytest.raises(StopLoopError):
        tp.run(path, 1_000_000, BacktestConfig(), notifier)
    assert (len(notifier.signals), len(notifier.errors)) == (2, 1)

    clock["now"] = closes.index[-1] + pd.Timedelta(hours=1)
    with pytest.raises(StopLoopError):  # restart on the same day: nothing to do
        tp.run(path, 1_000_000, BacktestConfig(), notifier)
    assert len(notifier.signals) == 2


def test_failed_save_is_retried_and_alerted_once_a_day(tmp_path, monkeypatch):
    closes = _closes()
    clock = {"now": closes.index[-1] + pd.Timedelta(hours=1)}
    sent = {"signals": 0, "errors": 0}
    saves = []

    class Feed:
        def __init__(self, config):
            pass

        def fetch_ohlcv(self, symbol, timeframe, since):
            return closes[[symbol]].set_axis(["close"], axis=1)

    class Notifier:
        async def send_signal(self, m):
            sent["signals"] += 1

        async def send_error(self, m):
            sent["errors"] += 1

    def flaky_write(path, data, fsync):
        saves.append(data)
        if len(saves) < 4:
            raise OSError("disk full")

    def fake_sleep(seconds):
        assert seconds == (tp.RETRY_SECONDS if len(saves) < 4 else tp.POLL_SECONDS)
        clock["now"] += pd.Timedelta(seconds=seconds)
        if len(saves) == 4:
            raise KeyboardInterrupt

    monkeypatch.setattr(tp, "DataFetcher", Feed)
    monkeypatch.setattr(tp, "atomic_write_json", flaky_write)
    monkeypatch.setattr(tp.time, "sleep", fake_sleep)
    monkeypatch.setattr(tp.pd.Timestamp, "now", lambda tz: clock["now"], raising=False)
    with pytest.raises(KeyboardInterrupt):
        tp.run(tmp_path / "s.json", 1_000_000, BacktestConfig(), Notifier())
    assert sent == {"signals": 1, "errors": 1}
    assert len(saves[-1]["history"]) == 1  # failed attempts left no trace
