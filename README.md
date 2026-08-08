# CryptoSage

A Streamlit dashboard for **historical crypto strategy backtesting** (rule-based and AI-signal) over 18 assets, layered with **live market data** (CoinGecko) and a **Fear & Greed** sentiment gauge. Every number on every page traces back to either a real computed backtest or a real live API call — nothing on screen is mocked or hardcoded.

## 1. Project Overview

CryptoSage lets you pick an asset, pick a strategy (or write your own buy/sell rule), and run a historical backtest against real OHLCV data — no live orders, no real money, no wallet. On top of that simulated-trading core, it layers a live market overview (total cap, dominance, top movers, sentiment) sourced from free public APIs, and a full risk/performance breakdown (Sharpe, Sortino, Calmar, VaR, drawdown, rolling metrics) computed from your own backtest run.

It started as a larger, config-driven ML training pipeline (Hydra configs, a `data_loader`/`factory`/`metrics` framework, multiple model architectures) that predated this dashboard. That pipeline has since been removed — everything below is the current, single, self-contained app.

**One thing this project deliberately is *not*:** a trading platform. There is no order execution, no wallet connection, no on-chain data, no news feed, and no real portfolio. See [Scope](#3-scope) for the full list of what was intentionally left out and why.

### Setup & Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Requires the `data/` folder (18 symbols × 1h/1d OHLCV CSVs) to sit next to `app.py` — edit `DATA_DIR` in `app.py` if it lives elsewhere. Trained models are cached under `models/` on first use, keyed by symbol + timeframe, so the first backtest with the "AI Strategy" preset for a given asset will take a few seconds longer than subsequent ones.

## 2. Structure

```
CryptoPredictions-main/
├── app.py                # Streamlit UI + page routing (~1,340 lines) — the only entry point
├── features.py            # CSV loading/cleanup + technical indicator engineering
├── strategies.py          # Preset strategy definitions + safe rule evaluator
├── backtest_engine.py     # The backtest simulator (fills, equity curve, trade log, core metrics)
├── ai_model.py             # XGBoost direction-classifier training/loading + out-of-sample guard
├── ai_insights.py          # Risk metrics (Sharpe/Sortino/Calmar/VaR/beta/drawdown/exposure)
├── data/                  # 18 symbols × {1h, 1d} OHLCV CSVs (see §6)
├── models/                # Cached trained models (*.joblib), written/read by ai_model.py
├── data_analysis.ipynb    # Standalone EDA notebook (not imported by the app)
├── requirements.txt
└── README.md
```

Every file above is imported somewhere in the chain `app.py → features.py / strategies.py / backtest_engine.py / ai_model.py / ai_insights.py`. There is no other code in the repo — an older, disconnected ML-pipeline scaffold (Hydra configs, `data_loader/`, `factory/`, `metrics/`, `utils/`, alternate `backtester.py`/`backtest/`, per-architecture model files, a `forecast.py` module, and their cached outputs) was removed because it shared no imports with `app.py` and would have been dead weight.

## 3. Scope

**In scope (built, real, live):**
- Historical backtesting of preset strategies (RSI mean-reversion, SMA crossover, MACD crossover, Bollinger breakout, AI model signal) or a custom rule, over any of the 18 symbols, on 1h or 1d bars.
- An XGBoost direction-classifier "AI Strategy," always evaluated **out-of-sample only** (see [§7 caveat](#7-future-scope) — enforced in code, not just documented).
- Full backtest analytics: equity curve vs. buy & hold, drawdown, trade log with CSV export, KPI cards, monthly returns heatmap, rolling Sharpe/volatility, trade return distribution, exposure timeline.
- Live market data for the same 18 symbols via CoinGecko's free public API (price, 24h change, market cap, volume) and a Fear & Greed gauge via alternative.me — both cached 60s, both fail soft ("Live data unavailable") rather than fake a number if the API is down.
- Light/dark theme toggle.

**Explicitly out of scope (no real data source, so not built — not even as a disabled placeholder):**
- Live buy/sell/order execution or anything resembling a trading panel.
- Wallet connect (MetaMask, WalletConnect, etc.) or any real deposit/withdrawal.
- On-chain analytics (whale transactions, gas fees, exchange flows) — needs node/indexer access.
- News feed, social sentiment, trending searches — needs a paid API.
- Token unlock calendars, listings, governance, airdrops.
- Leaderboards, copy trading, community strategies — no multi-user/accounts system exists.
- Staking, yield, "Earn" products, referrals.
- A "Portfolio" holding a real balance — the dashboard's portfolio card is derived entirely from your last simulated backtest run, not a wallet.

## 4. Tech Stack

| Layer | Choice |
|---|---|
| UI framework | [Streamlit](https://streamlit.io/) (custom CSS theme, no component library) |
| Charts | [Plotly](https://plotly.com/python/) (candlesticks, subplots, heatmaps, bar charts) |
| Data processing | pandas, NumPy |
| ML model | XGBoost (`XGBClassifier` for direction), scikit-learn utilities |
| Model persistence | joblib (`models/*.joblib`) |
| Live data | `requests` against CoinGecko (`/coins/markets`, `/global`) and alternative.me — both free, no API key |
| Language / runtime | Python 3 |
| Storage | Flat CSV files (no database); all app state is `st.session_state` (resets on restart) |

No backend server, no database, no auth — it's a single-process Streamlit app.

## 5. Architecture / Data Flow

```mermaid
flowchart TD
    subgraph Sources["Data sources"]
        CSV[("data/*.csv<br/>18 symbols · 1h + 1d OHLCV")]
        CG(["CoinGecko API<br/>live price / cap / volume"])
        FNG(["alternative.me API<br/>Fear &amp; Greed Index"])
    end

    CSV --> FEAT["features.py<br/>clean OHLC + build indicators<br/>(RSI, MACD, SMA/EMA, Bollinger, ATR)"]

    FEAT --> STRAT["strategies.py<br/>preset or custom buy/sell rule"]
    FEAT --> AIM["ai_model.py<br/>XGBoost direction classifier"]
    AIM -- "out-of-sample slice only" --> STRAT

    STRAT --> ENGINE["backtest_engine.py<br/>fills at next bar's open<br/>equity curve · trade log"]
    ENGINE --> RISK["ai_insights.py<br/>Sharpe · Sortino · Calmar · VaR · drawdown"]

    ENGINE --> APP{{"app.py — Streamlit UI"}}
    RISK --> APP
    CG --> APP
    FNG --> APP

    APP --> P1["Dashboard<br/>live overview + last backtest snapshot"]
    APP --> P2["Charts<br/>candlestick + indicator overlays"]
    APP --> P3["Strategy Lab<br/>run + inspect a backtest"]
    APP --> P4["Risk & Performance<br/>deep-dive on the last run"]
```

## 6. Dataset Info

- **Source:** the "CryptoPredictions" OHLCV dataset, sitting in `data/*.csv`.
- **Coverage:** 18 symbols — `XBTUSD, ETHUSD, BNBUSD, ADAUSD, DOGEUSD, SOLUSD, DOTUSD, LTCUSD, TRXUSD, AVAXUSD, LINKUSD, APTUSD, BCHUSD, NEARUSD, APEUSD, CROUSD, AXSUSD, EOSUSD` (36 CSV files total — each symbol has both timeframes).
- **Timeframes:** hourly (`*-1h-data.csv`) and daily (`*-1d-data.csv`) bars for every symbol.
- **Date range:** varies by symbol (newer coins have shorter history); Bitcoin's daily file runs 2015‑09‑26 → 2023‑06‑25 (2,830 rows), its hourly file the same span at ~68,000 rows.
- **Columns:** `Date, symbol, open, high, low, close, trades, volume, vwap, lastSize, turnover, homeNotional, foreignNotional`. `features.py` renames `Date`→`timestamp`, drops the stray index column, and recomputes each bar's true high/low envelope (some rows had open/close falling outside the recorded high/low).
- **Size:** ~36 MB total across all CSVs.
- **Not live:** this is historical data only, snapshotted as of the file dates above — it's what powers Charts, Strategy Lab, and Risk & Performance. Anything live-priced (Dashboard's market stats, top movers) comes from the CoinGecko/alternative.me APIs instead, not this dataset.

## 7. Future Scope

- **Re-enable a Forecast page.** A working quantile-regression forecasting module (`forecast.py`, trained on the same feature set) existed and was removed with the rest of the legacy scaffold when it lost its UI; the modeling approach is sound and could be rebuilt as a page if multi-horizon price forecasting becomes a priority again.
- **Richer backtest engine:** stop-loss/take-profit, position sizing beyond "100% in, 100% out," multi-asset/portfolio-level backtests, leverage — none of this exists yet; the engine is intentionally simple (one position at a time, full reinvestment) rather than faking configurability for it.
- **Re-wire `generate_ai_summary`:** `ai_insights.py` already contains a rule-based (non-LLM) natural-language performance summary generator that isn't currently called by any page — a good candidate for an "AI commentary" panel if that UX is wanted back.
- **Testing & CI:** there is currently no automated test suite (unit tests for `backtest_engine.py`'s fill logic and `ai_insights.py`'s metrics would be the highest-value place to start) or CI pipeline.
- **Resilience:** CoinGecko's free tier is rate-limited; a bigger cache TTL or a fallback provider would make the live pages more robust under heavy use.
- **Persistence:** all history/settings live in `st.session_state` and vanish on restart — a lightweight local DB (SQLite) would let backtest history and preferences survive across sessions.
- **Packaging:** no `Dockerfile` or pinned dependency versions (`requirements.txt` is unpinned) — worth adding before any real deployment.
- **License:** none specified yet — worth adding if this is meant to be shared or open-sourced.
