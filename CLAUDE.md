# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Python-based algorithmic trading bot for **Upbit** (Korean exchange, KRW markets). Features a backtesting engine with anti-lookahead enforcement (inspired by Jesse), strategy framework (inspired by Freqtrade's IStrategy), and risk management system. Spot trading only.

## Module CLAUDE.md (compass per directory)

Per-directory context lives in module-level `CLAUDE.md` files. Load the one matching your task scope before reading source:

- [`src/tradingbot/CLAUDE.md`](src/tradingbot/CLAUDE.md) — package overview, CLI/strategy/backtest/ML conventions
- [`scripts/CLAUDE.md`](scripts/CLAUDE.md) — operational scripts (healthcheck, Phase 6 pipeline, pre-push hook)
- [`tests/CLAUDE.md`](tests/CLAUDE.md) — pytest suite layout and fixture conventions

Each module also keeps an `anti-patterns.md` (append-only, build-breaking gotchas). Authoring rubric lives in the user-level `module-claude-md` skill.

## Commands

```bash
# One-shot bootstrap (venv + pinned deps + .env + git hooks): bash scripts/setup.sh
# Or manually (always use venv; constraints pin exact versions):
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]" -c constraints.txt

# Enable versioned git hooks (once per clone)
git config core.hooksPath scripts/git-hooks

# Running the CLI outside the repo root: set TRADINGBOT_HOME=/path/to/trading-bot

# Run tests
pytest tests/ -v

# Lint & format
ruff check src/ tests/
ruff format src/ tests/

# Type check
mypy src/

# Docker
docker build -t trading-bot .
docker-compose up -d

# Dashboard (optional)
pip install -e ".[dashboard]"
tradingbot dashboard

# ML (optional)
pip install -e ".[ml]"
```

### CLI Reference

```bash
# Data
tradingbot download --symbol BTC/KRW --timeframe 1h --since 2024-01-01
tradingbot data-list
tradingbot symbols

# Backtest (default: holdout-only window — last 20% of data, comparable to ml-backtest)
tradingbot backtest --strategy sma_cross --symbol BTC/KRW
tradingbot backtest --strategy sma_cross                      # Multi-symbol (uses config)
tradingbot backtest --strategy sma_cross --include-train      # Full data range
tradingbot backtest --strategy sma_cross --start 2024-06-01 --end 2024-12-31

# Scan & Optimize (scan/combine-scan also default to per-batch holdout)
tradingbot scan --top 15
tradingbot scan --sort-by total_return --top 20
tradingbot scan --include-train                               # Full data range
tradingbot scan --start 2024-06-01 --end 2024-12-31
tradingbot optimize --strategy sma_cross --symbol BTC/KRW --top 10
tradingbot optimize --strategy sma_cross --param-grid '{"fast_period":[10,20],"slow_period":[40,50]}'
tradingbot walk-forward --strategy sma_cross --symbol BTC/KRW --train-months 3 --test-months 1

# Filter combinations (no-code strategy building)
tradingbot combine --entry "trend_up:4 + rsi_oversold:30" --exit "rsi_overbought:70" --symbol BTC/KRW
tradingbot combine --entry "trend_up:4 + rsi_oversold:30 + lgbm_prob:0.45" --exit "rsi_overbought:70"
tradingbot combine-scan --top 15
tradingbot combine-scan --verify-top 5                        # Re-verify top N with full engine

# Selection pipeline (ML smart-train → scan(+lgbm) → validate → rank → deploy artifacts)
tradingbot pipeline                                           # defaults: top 5, rank by OOS avg_test_sharpe, ML on
tradingbot pipeline --no-ml                                   # rules/combine only (pre-ML behavior)
tradingbot pipeline --retrain-all --ml-stale-days 3           # force retrain / tighter freshness
tradingbot pipeline --skip-rules --top 3 --rank-by walk_forward_efficiency
# → results/pipeline/<run_id>/ (stage JSONs + summary.md + deploy/{paper.sh,live.sh,docker-compose.override.yml})

# External data (for ML features: kimchi premium, funding rate, FNG, USD/KRW)
tradingbot download-external --since 2024-01-01

# ML
tradingbot ml-train --symbol BTC/KRW --timeframe 1h --train-months 3 --test-months 1
tradingbot ml-train-all --workers 4
tradingbot ml-backtest --symbol BTC/KRW --timeframe 1h        # Default: holdout window from meta.json
tradingbot ml-backtest --symbol BTC/KRW --timeframe 1h --include-train
tradingbot ml-walk-forward --symbol BTC/KRW --timeframe 1h    # Time-honest LGBM (fresh model per window)
tradingbot ml-diagnostics --symbol BTC/KRW --timeframe 4h     # Calibration / feature importance / WF Sharpe report
tradingbot ml-tune --symbol BTC/KRW --timeframe 4h            # Optuna hyperparameter search
tradingbot ml-tune-all --workers 4                            # Optuna batch across every saved model
tradingbot ml-tune-thresholds --symbol BTC/KRW --timeframe 4h # Per-model entry/exit threshold sweep
tradingbot ml-tune-thresholds-all                             # Threshold sweep across every saved model

# Paper / Live trading
tradingbot paper --strategy sma_cross --symbol BTC/KRW --balance 1000000
tradingbot paper --strategy sma_cross --symbol BTC/KRW --websocket
tradingbot paper-trend --balance 2250000 --state-file state/trend_paper.json  # 8-coin daily trend portfolio, paper only
tradingbot paper --entry "trend_up:4 + rsi_oversold:30" --exit "rsi_overbought:70" --symbol BTC/KRW
tradingbot live --strategy sma_cross --symbol BTC/KRW --max-order 500000 --daily-loss-limit 200000
tradingbot live --strategy sma_cross --symbol BTC/KRW --max-order-pct 1.2 --daily-loss-stops 3  # 잔고 비례 동적 한도
tradingbot live --strategy ML+ADXTrend --symbol BTC/KRW --websocket
tradingbot status
tradingbot balance
```

## Architecture

### Anti-Lookahead Design (Core Principle)
The backtest engine iterates candle-by-candle, only passing confirmed (closed) candles to strategy methods. The strategy can never access the current incomplete candle or future data. This is enforced structurally in `src/tradingbot/backtest/engine.py` — not by convention.

### Backtest Loop (Multi-Symbol)
```
Pre-compute: strategy.indicators(full_df) per symbol  ← O(N), once
  (strategies with supports_precompute=False use per-iteration fallback)

Build unified timeline from all symbols' timestamps

For each timestamp ts:
  Phase 1 — fills:
    fill_candle = symbol_candles[idx]
    Check stop losses, fill pending orders

  Phase 2 — strategy evaluation:
    visible_df = indicator_df[0..idx-1]  ← strategy sees ONLY past candles
    strategy.should_exit(visible_df)
    strategy.should_entry(visible_df) — blocked if stop loss fired this candle
    Risk manager validates → fill at fill_candle's open + slippage

  Phase 3 — update prices & record equity
```

### Strategy Interface
Strategies inherit from `Strategy` and implement three methods:
- `indicators(df)` — Append indicator columns to DataFrame
- `should_entry(df, symbol)` → `Signal | None`
- `should_exit(df, symbol, position)` → `Signal | None`

7 built-in strategies registered via `src/tradingbot/strategy/registry.py`: `sma_cross`, `rsi_mean_reversion`, `macd_momentum`, `bollinger_breakout`, `multi_tf`, `volume_breakout`, `lgbm`

### Module Responsibilities

> Paths below are rooted at the package directory `src/tradingbot/` unless otherwise noted.

- `src/tradingbot/core/models.py` — Dataclasses: Candle, Signal (frozen), Order, Trade, Position, PortfolioState (mutable)
- `src/tradingbot/core/enums.py` — OrderSide, SignalType, PositionSide, OrderStatus
- `src/tradingbot/strategy/base.py` — Abstract `Strategy` class with `indicators()`, `should_entry()`, `should_exit()`, `supports_precompute`
- `src/tradingbot/strategy/registry.py` — Strategy name → class lookup for the 7 built-in strategies
- `src/tradingbot/strategy/combined.py` — CombinedStrategy: AND entry (role-aware skip, ML strength collection) + OR exit with entry_index for trailing stops
- `src/tradingbot/strategy/lgbm_strategy.py` — LGBMStrategy: LightGBM model inference + Half-Kelly position sizing (empirical avg_win/avg_loss ratio from training meta). Default thresholds: entry 0.45 / exit 0.30 (calibrated probabilities cluster below 0.50 due to isotonic squashing toward base rate). Reads per-symbol entry/exit thresholds from meta when present (Phase 5 threshold tuner output) — falls back to CLI/param defaults otherwise. `set_model()` injects pre-trained models for time-honest walk-forward.
- `src/tradingbot/strategy/examples/` — 6 built-in strategy files (sma_cross, rsi_mean_reversion, macd_momentum, bollinger_breakout, multi_timeframe, volume_breakout)
- `src/tradingbot/strategy/filters/` — 35 reusable filters with role tagging (entry/trend/volatility/volume/exit)
  - `base.py` — BaseFilter ABC with `role` field + `check_exit(df, entry_index)` for trailing exits + `vectorized_entry/exit()` for screening
  - `trend.py` — TrendUp/Down, AdxStrong, IchimokuAbove, AroonUp
  - `momentum.py` — RsiOversold, RsiOverbought, MacdCrossUp, StochOversold, CciOversold, RocPositive, MfiOversold
  - `price.py` — PriceBreakout, EmaAbove, BbUpperBreak, EmaCrossUp, DonchianBreak
  - `volatility.py` — AtrBreakout, KeltnerBreak, BbSqueeze, BbBandwidthLow, RealizedVolLow/High (레짐 게이트: 실현변동성 백분위)
  - `session.py` — SessionKst: KST 세션 시간대 진입 게이트 (overnight wrap 지원, 청산은 항상 허용)
  - `volume.py` — VolumeSpike, ObvRising, MfiConfirm
  - `exit.py` — StochOverbought, CciOverbought, MfiOverbought, ZscoreExtreme, PctFromMaExit, AtrTrailingExit
  - `ml.py` — LgbmProbFilter: ML probability as entry veto + Half-Kelly strength for position sizing
  - `registry.py` — 35 filters registered, 48 combine templates, parse_filter_spec/parse_filter_string
- `src/tradingbot/backtest/engine.py` — Core backtest loop, multi-symbol support, indicator pre-computation (most critical file). Reindexes precomputed indicators to match config-date-sliced data so iloc lookups stay aligned.
- `src/tradingbot/backtest/vectorized.py` — Vectorized screening engine for fast combine-scan (~100x vs candle-by-candle). NOT for live/paper — screening only. Computes indicators on the full df, then slices the indicator frame by timestamp so warmup is preserved.
- `src/tradingbot/backtest/holdout.py` — `resolve_holdout_window()` shared helper. Default behavior for backtest/combine/scan/combine-scan slices to the data's last 20% so rule-based runs are directly comparable to `ml-backtest` (which uses meta.json `holdout_start`). Precedence: `--start`/`--end` > `--include-train` > auto holdout. Multi-symbol picks the cutoff in the symbols' common timestamp window.
- `src/tradingbot/backtest/parallel.py` — Spawn-safe parallel workers for scan/combine-scan. Routes combined templates to vectorized engine (rule-based) or full engine (ML templates). Imports `holdout.resolve_holdout_window` directly (avoids pulling Typer/Console).
- `src/tradingbot/backtest/simulator.py` — Order fill simulation with slippage and fees (Upbit: 0.05%)
- `src/tradingbot/backtest/report.py` — Performance metrics: Sharpe, Sortino, max drawdown, win rate, profit factor
- `src/tradingbot/backtest/optimizer.py` — Grid search parameter optimization with parallel execution, optional `progress` parameter
- `src/tradingbot/backtest/walk_forward.py` — Walk-forward validation: expanding train windows + `EMBARGO_CANDLES`(150) gap — ML WF와 동일 프레임(정본 상수는 여기, `ml/walk_forward.py`가 re-export). Optional `progress` parameter. `WalkForwardValidator` (registry strategies, per-window grid optimization) + `walk_forward_combined` (fixed-filter combined strategies)
- `src/tradingbot/backtest/pipeline.py` — Selection pipeline orchestrator (`tradingbot pipeline`), 6 stages: ML smart-train (missing/stale models via `_needs_training`, `--retrain-all`/`--no-ml-train`) → scan (rules + combine templates + lgbm) → select top-N (min-trades gate; lgbm competes as kind="ml", lgbm_prob templates as kind="combined") → validate (rules: walk-forward, ml: `MLStrategyWalkForward` fresh-model-per-window; lgbm_prob templates: same runner + `strategy_factory`가 윈도우 모델을 `LgbmProbFilter.set_model`로 주입 = `ml_walk_forward_combined`; `serialize_ml_wf_report`가 %→fraction 정규화) → OOS rank (`validation` provenance column, None-metric demotion) → deploy artifacts (generated only, never executed; ml winner = `--strategy lgbm` + model dependency note). 검증은 전 종류가 단일 윈도우 프레임(`--wf-train-months`(6)/`--wf-test-months`(2), expanding+embargo). Stage 0은 `--ml-tune`(Optuna, meta 타깃 상속)·`--ml-tune-thresholds`(임계값 스윕) opt-in을 지원하고, 스마트 갱신 재학습은 meta의 `tuning.best_params`·타깃 설정을 보존한다. 검증은 튜닝 파라미터를 의도적으로 미상속(선택 편향 차단). Run outputs: `results/pipeline/<run_id>/` stage JSONs read by the dashboard Pipeline page
- `src/tradingbot/ml/features.py` — 10 technical features + 6 optional external features (kimchi premium, funding rate, FNG, USD/KRW) + 12 optional extras (regime/lag/session, opt-in via `include_extra`).
- `src/tradingbot/ml/targets.py` — 4h forward-return labelling: `binary` (default), `atr` (volatility-scaled threshold), `triple-barrier` (TP/SL/timeout). CLI default is `binary`; `--target-kind` selects.
- `src/tradingbot/ml/trainer.py` — LGBMTrainer: train, evaluate, calibrate (isotonic), save/load (.lgb + _meta.json + _cal.json)
- `src/tradingbot/ml/walk_forward.py` — MLWalkForwardTrainer: purged expanding window + embargo (150 candles) + 20% holdout (half eval, half calibrator fit). Persists `train_end` / `holdout_start` / `holdout_end` / `data_end` + `avg_win_loss_ratio` to meta.json so downstream commands can slice and Kelly-size correctly.
- `src/tradingbot/ml/strategy_walk_forward.py` — MLStrategyWalkForward: time-honest LGBM walk-forward (`ml-walk-forward` CLI). Trains a fresh model per expanding window (Path B: single training with inner train/val split for early stopping), injects via `LGBMStrategy.set_model()`, then runs the standard backtest engine on the test window — no in-sample inference contamination.
- `src/tradingbot/ml/diagnostics.py` — Pure metric helpers (Brier, ECE, MCE, prediction-distribution summaries) consumed by the `ml-diagnostics` CLI. Wraps `MLWalkForwardTrainer` + `MLStrategyWalkForward` to produce a comparable per-(symbol, timeframe) report (calibration, feature importance, WF Sharpe).
- `src/tradingbot/ml/tuner.py` — LGBMTuner: Optuna-driven hyperparameter search. Each trial reuses `MLStrategyWalkForward` so the objective (`holdout_sharpe` / `holdout_cum_return` / `holdout_auc`) matches what we report. Budget-bounded by `n_trials` + `time_budget_sec`; persists `best_params` to meta.
- `src/tradingbot/ml/threshold_tuner.py` — Per-model entry/exit threshold sweep on the saved booster + calibrator (no retraining). Runs a cheap holdout backtest per (entry, exit) grid combo; writes winners back into meta so `LGBMStrategy._load_model` picks them up automatically.
- `src/tradingbot/ml/parallel.py` — Spawn-safe parallel workers (ProcessPoolExecutor): `train_pair` (`ml-train-all`), `tune_pair` (`ml-tune-all` Optuna batch), `tune_thresholds_pair` (`ml-tune-thresholds-all`). All forward holdout AUC/precision and persist per-model JSON in-worker so the parent only ferries summary fields.
- `src/tradingbot/ml/utils.py` — Shared ML helpers (Half-Kelly position sizing with empirical avg_win/avg_loss ratio).
- `src/tradingbot/data/fetcher.py` — CCXT-based OHLCV download with Upbit rate limiting
- `src/tradingbot/data/external_fetcher.py` — External data: Binance OHLCV, funding rate, FRED USD/KRW, Fear & Greed Index
- `src/tradingbot/data/storage.py` — Parquet file I/O with auto-merge on save
- `src/tradingbot/data/indicators.py` — 19 technical indicator wrappers (SMA, EMA, RSI, MACD, BB, ATR, Stochastic, ADX, Ichimoku, Aroon, CCI, ROC, MFI, OBV, Keltner, Donchian, Z-score, PctFromMA, Volume SMA)
- `src/tradingbot/exchange/base.py` — Abstract exchange interface (BaseExchange ABC)
- `src/tradingbot/exchange/ccxt_exchange.py` — CCXT async implementation for Upbit (retry + rate limiting)
- `src/tradingbot/exchange/paper.py` — Paper trading exchange (simulated fills, portfolio tracking)
- `src/tradingbot/exchange/ws_client.py` — Upbit WebSocket client (real-time ticker, auto-reconnect, interruptible cooldown)
- `src/tradingbot/live/engine.py` — Async live/paper trading loop (polling, candle detection, signal execution). Syncs WebSocket prices to `PaperExchange` each tick, recalculates stop loss from filled price, enforces stop in `_tick_symbol` with notification, uses slippage-adjusted expected price for sizing/validation, records equity each tick.
- `src/tradingbot/live/state.py` — JSON-based state persistence with atomic write (positions, equity history, crash recovery)
- `src/tradingbot/live/control.py` — Dashboard→engine control file (entry pause/resume kill-switch; engine polls it each tick, new entries only — exits/stops/rails unaffected)
- `src/tradingbot/live/trend_paper.py` — Paper-only daily trend portfolio (8 coins, Donchian ensemble, vol-scaled weights); own state file, independent of `LiveEngine`
- `src/tradingbot/live/order_manager.py` — Order lifecycle (submit, poll, timeout cancel, market re-order)
- `src/tradingbot/risk/manager.py` — Position sizing (fixed-fractional), drawdown circuit breaker, stop loss. Max-open-positions cap exempts pyramiding adds (held symbol ≠ new slot)
- `src/tradingbot/risk/pyramiding.py` — Signal-triggered pyramiding gate shared by backtest/live engines (`pyramiding.enabled` config, default off): held symbol re-evaluates entry when free cash ≥ max(50k KRW, `min_add_cash_pct`×equity); fill merges via `Position.add_tranche` (size-weighted avg entry, `entry_time` preserved — trailing exits anchor on it), stop/TP re-derived from blended avg. Inert under full sizing until deposits create idle cash
- `src/tradingbot/risk/validators.py` — Pre-trade safety (max order size, daily loss limit, cooldown). Limits accept absolute KRW and/or equity-relative form (`--max-order-pct`, `--daily-loss-stops`); effective limit = min of those set, so deposits rescale limits without redeploying
- `src/tradingbot/notifications/telegram.py` — Telegram Bot API notifications
- `src/tradingbot/dashboard/` — Streamlit GUI with full CLI parity: `app.py` (mode router) + `views/` pages (Live Monitor·Trading·Backtest·Combine·ML·Pipeline·Data·Models·Jobs). `forms.py` auto-generates command forms via click introspection (`PAGE_COMMANDS` parity ratchet enforced by tests/test_dashboard_forms.py); `jobs.py` runs long commands as detached CLI subprocesses tracked on disk (`personal/gui_jobs/`, SIGINT cancel, duplicate state-file guard for paper/live)
- `src/tradingbot/config.py` — Pydantic settings from YAML + .env override
- `src/tradingbot/utils/io.py` — Shared atomic JSON write helper (`atomic_write_json`: tmp + `os.replace`), used by pipeline stage artifacts
- `src/tradingbot/utils/logging.py` — Console + JSON file logging with daily rotation (LOG_DIR env)

### Data Format
Candle data stored as Parquet: `data/{SYMBOL}_{QUOTE}/{timeframe}.parquet`
(e.g., `data/BTC_KRW/1h.parquet`)
