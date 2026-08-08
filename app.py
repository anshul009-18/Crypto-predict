"""
CryptoSage -- crypto dashboard (CoinMarketCap / Binance /
TradingView-style IA), trimmed to four pages: Dashboard, Charts, Strategy
Lab, Risk & Performance.

Run with:
    streamlit run app.py

This file is UI/UX + page routing only. Every real computation (backtesting,
AI direction model, risk metrics, AI-generated insights) lives in
features.py / strategies.py / backtest_engine.py / ai_model.py /
ai_insights.py and is completely untouched -- this file calls those
functions and presents the results.

Data sources (every number on every page traces to one of these):
  1. Historical/backtested data -- our 18 symbols in data/*.csv, via
     features.py/backtest_engine.py/ai_model.py. Powers Charts, Strategy Lab,
     Risk & Performance, and Dashboard's condensed portfolio snippet.
  2. Live market data -- CoinGecko's free public API (no key required).
     Powers Dashboard's global stats + top movers for our 18 tracked
     symbols. Cached 60s, wrapped in try/except: if the API is unreachable,
     the UI says "Live data unavailable" instead of faking a number.
  3. Fear & Greed Index -- alternative.me's free public API (no key
     required). Powers the Dashboard's sentiment gauge.

Explicitly NOT built, because there is no real data source for it: live
buy/sell/order execution, wallet connect, on-chain analytics, news/social
sentiment, token unlock/listing calendars, leaderboards/copy trading,
staking/yield/"Earn" products.

Honesty notes:
  - The "Portfolio value" card on Dashboard is derived entirely from the
    most recent Strategy Lab run (result.metrics) -- it is a simulated,
    historical position, not a real wallet balance.
  - "Strategy Lab" runs a historical backtest; nothing on that page places
    a real order.
  - History/theme preference is session-only (st.session_state), not backed
    by a database -- it resets when the Streamlit process restarts.
"""
import glob
import os
import itertools
import re
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

from features import load_and_normalize, build_features
from strategies import PRESET_STRATEGIES, evaluate_condition
from backtest_engine import run_backtest
from ai_model import train_direction_model, load_direction_model, add_ai_predictions, get_out_of_sample_slice
from ai_insights import compute_risk_metrics

APP_NAME = "CryptoSage"
st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="collapsed")

DATA_DIR = "data"
MODEL_DIR = "models"
DEFAULT_ASSET = "XBTUSD"
DEFAULT_COMMISSION_PCT = 0.1  # trading fee, % per side
DEFAULT_SLIPPAGE_PCT = 0.05  # adverse fill assumption, % per side

SYMBOL_NAMES = {
    "XBTUSD": "Bitcoin", "ETHUSD": "Ethereum", "BNBUSD": "BNB", "ADAUSD": "Cardano",
    "DOGEUSD": "Dogecoin", "SOLUSD": "Solana", "DOTUSD": "Polkadot", "LTCUSD": "Litecoin",
    "TRXUSD": "TRON", "AVAXUSD": "Avalanche", "LINKUSD": "Chainlink", "APTUSD": "Aptos",
    "BCHUSD": "Bitcoin Cash", "NEARUSD": "NEAR Protocol", "APEUSD": "ApeCoin",
    "CROUSD": "Cronos", "AXSUSD": "Axie Infinity", "EOSUSD": "EOS",
}

# CoinGecko coin ids for our 18 symbols -- the only mapping the live-data
# helpers below are allowed to use (no other symbols are ever requested).
SYMBOL_TO_COINGECKO_ID = {
    "XBTUSD": "bitcoin", "ETHUSD": "ethereum", "BNBUSD": "binancecoin", "ADAUSD": "cardano",
    "DOGEUSD": "dogecoin", "SOLUSD": "solana", "DOTUSD": "polkadot", "LTCUSD": "litecoin",
    "TRXUSD": "tron", "AVAXUSD": "avalanche-2", "LINKUSD": "chainlink", "APTUSD": "aptos",
    "BCHUSD": "bitcoin-cash", "NEARUSD": "near", "APEUSD": "apecoin",
    "CROUSD": "crypto-com-chain", "AXSUSD": "axie-infinity", "EOSUSD": "eos",
}

LOOKBACK_OPTIONS = ["1H", "1D", "1W", "1M", "1Y", "5Y", "All time"]
LOOKBACK_LABELS = {
    "1H": "Last hour", "1D": "Last day", "1W": "Last week", "1M": "Last month",
    "1Y": "Last year", "5Y": "Last 5 years", "All time": "All time",
}
LOOKBACK_TIMEDELTA = {
    "1H": pd.Timedelta(hours=1), "1D": pd.Timedelta(days=1), "1W": pd.Timedelta(weeks=1),
    "1M": pd.Timedelta(days=30), "1Y": pd.Timedelta(days=365), "5Y": pd.Timedelta(days=365 * 5),
    "All time": None,
}

NAV_ITEMS = ["Dashboard", "Charts", "Strategy Lab", "Risk & Performance"]

PRIMARY_COLOR = "#3B82F6"
DARK_COLORS = {
    "bg": "#0B0F1C", "card": "#141A2A", "elevated": "#1B2236",
    "success": "#3DD68C", "danger": "#F0637A", "warning": "#F59E0B", "purple": "#8B5CF6",
    "border": "rgba(255,255,255,0.08)", "text": "#FFFFFF", "text_secondary": "#8B93A7",
}
LIGHT_COLORS = {
    "bg": "#F4F6FB", "card": "#FFFFFF", "elevated": "#EEF1F7",
    "success": "#15803D", "danger": "#C22B45", "warning": "#B45309", "purple": "#6D4CC4",
    "border": "rgba(15,23,42,0.10)", "text": "#0F172A", "text_secondary": "#5B6479",
}


def get_colors():
    mode = st.session_state.get("theme_mode", "dark")
    c = dict(LIGHT_COLORS if mode == "light" else DARK_COLORS)
    c["primary"] = PRIMARY_COLOR
    return c


# -------------------------------------------------------------------------- #
# Icons (hand-built, Lucide-style: 24x24, 2px rounded stroke)
# -------------------------------------------------------------------------- #
_ICON_PATHS = {
    "bar_chart": '<line x1="4" y1="20" x2="4" y2="12"/><line x1="10" y1="20" x2="10" y2="6"/><line x1="16" y1="20" x2="16" y2="14"/><line x1="20" y1="20" x2="20" y2="9"/>',
    "trending_up": '<polyline points="3 17 9 11 13 15 21 6"/><polyline points="15 6 21 6 21 12"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><polyline points="12 7 12 12 16 14"/>',
    "pie_chart": '<path d="M12 3v9l7.5 4.5A9 9 0 1 0 12 3z"/>',
}


def icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    path = _ICON_PATHS.get(name, "")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{path}</svg>')


# -------------------------------------------------------------------------- #
# Theme
# -------------------------------------------------------------------------- #
def inject_theme():
    C = get_colors()
    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, sans-serif; }}
        .stApp {{ background: {C['bg']}; }}
        section[data-testid="stSidebar"] {{ display: none; }}
        /* Streamlit's own fixed header is ~60px tall with a very high z-index;
           anything less here lets our sticky nav bar render partly behind it. */
        .block-container {{ padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1500px; }}

        /* Browsers show a default (often garish, sometimes red/orange) focus
           ring on whatever was last clicked -- e.g. the Advanced expander
           header. Replace it everywhere with one consistent, theme-colored
           ring instead of turning focus off outright (that would break
           keyboard accessibility). */
        .stApp *:focus {{ outline: none !important; box-shadow: none !important; }}
        .stApp *:focus-visible {{ outline: 2px solid {C['primary']}66 !important; outline-offset: 2px; border-radius: 8px; }}

        .nav-bar, div[class*="st-key-nav-bar-"] {{
            position: sticky; top: 3.75rem; z-index: 999;
            background: {C['card']}EB; backdrop-filter: blur(10px);
            border: 1px solid {C['border']}; border-radius: 16px;
            padding: 10px 16px; margin-bottom: 20px;
        }}
        div[class*="st-key-nav-bar-"] div[data-testid="stVerticalBlock"] {{ gap: 0; }}
        .nav-logo {{ display: flex; align-items: center; gap: 10px; white-space: nowrap; }}
        .nav-logo .brand-mark {{
            width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
            background: linear-gradient(135deg, {C['primary']}, {C['purple']}); box-shadow: 0 4px 12px {C['primary']}4D;
            flex-shrink: 0;
        }}
        .nav-logo .brand-text {{
            font-size: 21px; font-weight: 800; letter-spacing: -0.4px; color: {C['text']};
            background: linear-gradient(90deg, {C['text']}, {C['primary']});
            -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
        }}

        .app-title {{ font-size: 30px; font-weight: 800; color: {C['text']}; margin-bottom: 2px; letter-spacing: -0.5px; }}
        .app-subtitle {{ font-size: 14.5px; color: {C['text_secondary']}; margin-bottom: 20px; }}
        .section-title {{ font-size: 18px; font-weight: 700; color: {C['text']}; margin: 0 0 14px 0; display:flex; align-items:center; gap:8px; }}

        /* A 1px hairline border does the separating, not a heavy shadow.
           Large cards = 20px radius, nested/small = 14px. */
        .glass-card, div[class*="st-key-glass-card-"],
        .control-bar, div[class*="st-key-control-bar-"],
        .dash-card, div[class*="st-key-dash-card-"],
        .ai-card, div[class*="st-key-ai-card-"] {{
            background: {C['card']}; border: 1px solid {C['border']}; border-radius: 20px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.16);
        }}
        .glass-card, div[class*="st-key-glass-card-"] {{ padding: 24px; margin-bottom: 22px; animation: fadeIn 0.3s ease; }}
        .control-bar, div[class*="st-key-control-bar-"] {{ padding: 18px 22px 6px 22px; margin-bottom: 20px; }}
        .dash-card, div[class*="st-key-dash-card-"] {{ padding: 24px; height: 100%; }}
        .ai-card, div[class*="st-key-ai-card-"] {{
            background: linear-gradient(160deg, {C['primary']}22, {C['primary']}05);
            border: 1px solid {C['primary']}44; padding: 24px; height: 100%;
        }}
        @keyframes fadeIn {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; transform: translateY(0); }} }}

        /* Typography scale: uppercase label above, big value, muted caption below.
           nowrap + keep-all stop a long formatted number (e.g. a market cap)
           from splitting mid-digit onto a second line inside a narrow card. */
        .stat-label, .kpi-label {{
            color: {C['text_secondary']}; font-size: 11px; font-weight: 600;
            text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 6px;
        }}
        .stat-value, .kpi-value {{ font-size: 26px; font-weight: 800; line-height: 1.15; color: {C['text']}; white-space: nowrap; }}
        .stat-value-sm {{ font-size: 16px; font-weight: 700; line-height: 1.1; color: {C['text']}; }}
        .stat-caption, .kpi-sub {{ font-size: 12px; font-weight: 500; margin-top: 4px; color: {C['text_secondary']}; }}

        .stack-gap {{ height: 20px; }}

        .kpi-card, div[class*="st-key-kpi-card-"] {{
            background: {C['elevated']}; border: 1px solid {C['border']}; border-radius: 14px;
            padding: 16px 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.16);
            transition: transform 0.18s ease, box-shadow 0.18s ease; height: 100%; overflow: hidden;
        }}
        .kpi-card:hover, div[class*="st-key-kpi-card-"]:hover {{ transform: translateY(-3px); box-shadow: 0 10px 28px rgba(0,0,0,0.25); }}

        .pill {{ display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: 11px; font-weight: 700; margin-right: 6px; }}
        .pill-low {{ background: rgba(34,197,94,0.15); color: {C['success']}; }}
        .pill-medium {{ background: rgba(245,158,11,0.15); color: {C['warning']}; }}
        .pill-high {{ background: rgba(239,68,68,0.15); color: {C['danger']}; }}
        .pill-adaptive {{ background: {C['primary']}22; color: {C['primary']}; }}
        .badge {{
            display: inline-flex; align-items: center; gap: 6px; background: {C['elevated']};
            border: 1px solid {C['border']}; border-radius: 999px; padding: 6px 14px;
            font-size: 12.5px; font-weight: 600; color: {C['text']}; margin-right: 8px;
        }}

        .progress-track {{ background: {C['elevated']}; border: 1px solid {C['border']}; border-radius: 999px; height: 8px; width: 100%; overflow: hidden; }}
        .progress-fill {{ height: 8px; border-radius: 999px; transition: width 0.5s ease; }}

        h1, h2, h3 {{ color: {C['text']} !important; font-weight: 700 !important; }}
        p, span, div {{ color: {C['text']}; }}
        .muted {{ color: {C['text_secondary']}; }}

        .stButton > button {{ border-radius: 12px; font-weight: 600; border: 1px solid {C['border']}; transition: all 0.15s ease; }}
        .stButton > button:hover {{ transform: translateY(-1px); }}
        .stButton > button[kind="primary"] {{ background: {C['primary']}; border: none; }}

        div[class*="st-key-nav_"] button {{ background: transparent !important; color: {C['text_secondary']} !important; border: none !important; font-weight: 600 !important; }}
        div[class*="st-key-navactive_"] button {{
            background: {C['elevated']} !important; color: {C['text']} !important; border: none !important;
            font-weight: 800 !important; border-radius: 10px !important;
        }}

        .dash-card-title {{ font-size: 14.5px; font-weight: 700; color: {C['text']}; margin-bottom: 14px; }}

        .tx-row {{ display: flex; align-items: center; gap: 10px; padding: 9px 0; border-bottom: 1px solid {C['border']}; }}
        .tx-row:last-child {{ border-bottom: none; }}

        /* Plotly charts default to a white panel background in Streamlit's base
           theme -- force transparent so they blend into the cards (both modes,
           since dark_layout() already paints the card's own bg behind them). */
        div[data-testid="stPlotlyChart"] {{ background: transparent !important; }}

        /* Default (unkeyed) form widgets otherwise render with Streamlit's light-theme
           white background, which looks broken against dark-mode cards. This
           Streamlit version builds selects/inputs on react-aria (no data-baseweb
           hooks), so target the testids/roles it actually renders. */
        .stApp [data-testid="stSelectbox"] [role="group"],
        .stApp [data-testid="stNumberInputContainer"],
        .stApp [data-testid="stTextInput"] [role="group"] {{
            background: {C['elevated']} !important; border: 1px solid {C['border']} !important; border-radius: 10px !important;
        }}
        .stApp [data-testid="stSelectbox"] input, .stApp [data-testid="stSelectbox"] svg,
        .stApp [data-testid="stNumberInputField"], .stApp [data-testid="stTextInput"] input {{
            color: {C['text']} !important; fill: {C['text_secondary']};
        }}
        /* Disabled inputs (the honest "not yet available" fields in Advanced)
           were unreadable: the rule above forces full-opacity text color, but
           the browser's own disabled-field dimming (opacity, not color) was
           still stacking on top of it. Pin both color AND opacity so the text
           is legibly muted instead of nearly invisible. */
        .stApp input:disabled, .stApp textarea:disabled, .stApp select:disabled,
        .stApp [aria-disabled="true"] input {{
            opacity: 1 !important; -webkit-text-fill-color: {C['text_secondary']} !important; color: {C['text_secondary']} !important;
        }}
        [role="listbox"] {{ background: {C['elevated']} !important; border: 1px solid {C['border']}; border-radius: 10px; }}
        [role="listbox"] [role="option"] {{ color: {C['text']} !important; }}
        /* Overlay/indicator toggle buttons on Charts (render_toggle_group) --
           same st-key mechanism as the nav bar, so it's guaranteed themed
           correctly (unlike st.multiselect's internal chip styling, which
           this Streamlit build has no reliable hook for). */
        div[class*="st-key-tgl_off_"] button {{
            background: {C['elevated']} !important; color: {C['text_secondary']} !important; border: 1px solid {C['border']} !important;
        }}
        div[class*="st-key-tgl_on_"] button {{
            background: {C['primary']}22 !important; color: {C['primary']} !important;
            border: 1px solid {C['primary']}55 !important; font-weight: 700 !important;
        }}
        .stApp button {{ background: {C['elevated']}; color: {C['text']}; border: 1px solid {C['border']}; }}
        .stApp button[kind="primary"] {{ background: {C['primary']}; color: #FFFFFF; border: none; }}
        .stApp [data-testid="stExpander"] {{ background: {C['elevated']}; border: 1px solid {C['border']} !important; border-radius: 14px; }}
        .stApp [data-testid="stExpander"] summary {{ border-radius: 14px; }}
        .stApp [data-testid="stDataFrame"] {{ border: 1px solid {C['border']}; border-radius: 12px; overflow: hidden; }}

        /* Plain HTML table (Trade History) -- styled directly with our theme
           colors since st.dataframe's grid ignores them (see render_html_table). */
        .themed-table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
        .themed-table th {{
            position: sticky; top: 0; text-align: left; padding: 8px 10px; background: {C['elevated']};
            font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px;
            color: {C['text_secondary']}; border-bottom: 1px solid {C['border']}; white-space: nowrap;
        }}
        .themed-table td {{
            padding: 7px 10px; border-bottom: 1px solid {C['border']}; color: {C['text']}; white-space: nowrap;
        }}
        .themed-table tr:last-child td {{ border-bottom: none; }}

        /* Same label/value scale applied to every st.metric on the site. */
        .stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricLabel"] p {{
            font-size: 11px !important; font-weight: 600 !important; text-transform: uppercase;
            letter-spacing: 0.6px; color: {C['text_secondary']} !important;
        }}
        .stApp [data-testid="stMetricValue"] {{ font-size: 26px !important; font-weight: 800 !important; line-height: 1.1; }}
    </style>
    """, unsafe_allow_html=True)


def risk_pill(label: str) -> str:
    cls = {"Low": "pill-low", "Medium": "pill-medium", "High": "pill-high", "Adaptive": "pill-adaptive"}.get(label, "pill-medium")
    return f'<span class="pill {cls}">{label} risk</span>'


def progress_bar(pct: float, color: str) -> str:
    pct = max(0, min(pct, 100))
    return f'<div class="progress-track"><div class="progress-fill" style="width:{pct}%; background:{color};"></div></div>'


_card_seq = itertools.count()


@contextmanager
def card(css_class: str):
    """A themed card that actually contains the widgets placed inside it.

    st.markdown('<div class="x">') ... st.markdown('</div>') does NOT nest in
    Streamlit's real DOM -- each call becomes its own sibling element, so any
    widget "between" them ends up outside the box, unstyled. st.container(key=...)
    is the real nesting primitive: Streamlit stamps a stable `st-key-<key>` class
    on the actual wrapping div, which inject_theme()'s CSS targets via
    `[class*="st-key-{css_class}-"]` for every css_class used here.
    """
    with st.container(key=f"{css_class}-{next(_card_seq)}"):
        yield


def stat_card(label: str, value: str, sub: str = "", color: str = None):
    color = color or get_colors()["text"]
    with card("kpi-card"):
        st.markdown(f"""
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{color};">{value}</div>
        <div class="kpi-sub muted">{sub}</div>
        """, unsafe_allow_html=True)


def render_toggle_group(label: str, options: list, state_key: str, default: list) -> list:
    """st.multiselect's chip styling comes from a Streamlit-internal
    component this app can't reliably theme (this version has "no
    data-baseweb hooks" per the note above -- the chips kept rendering in
    Streamlit's default color no matter what CSS we threw at them). A row of
    our own st.button toggles uses the exact same
    `div[class*="st-key-..."] button` styling mechanism the nav bar already
    uses successfully, so it's guaranteed to follow the theme."""
    if state_key not in st.session_state:
        st.session_state[state_key] = list(default)
    st.markdown(f'<div class="stat-label" style="margin-bottom:6px;">{label}</div>', unsafe_allow_html=True)
    cols = st.columns(len(options))
    for col, opt in zip(cols, options):
        selected = opt in st.session_state[state_key]
        btn_key = f"tgl_on_{state_key}_{opt}" if selected else f"tgl_off_{state_key}_{opt}"
        if col.button(opt, key=btn_key, use_container_width=True):
            if selected:
                st.session_state[state_key].remove(opt)
            else:
                st.session_state[state_key].append(opt)
            st.rerun()
    return st.session_state[state_key]


def format_compact_currency(value) -> str:
    """$2,279,049,638,639 doesn't fit in a narrow KPI card without wrapping
    mid-digit -- format large dollar amounts as $2.28T / $54.05B / $3.10M
    instead. Small amounts (e.g. an asset's price) fall through unchanged."""
    if value is None:
        return "n/a"
    sign = "-" if value < 0 else ""
    v = abs(value)
    if v >= 1e12:
        return f"{sign}${v / 1e12:.2f}T"
    if v >= 1e9:
        return f"{sign}${v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{sign}${v / 1e6:.2f}M"
    return f"{sign}${v:,.0f}"


# -------------------------------------------------------------------------- #
# Historical data helpers (from data/*.csv, via features.py -- unchanged backend)
# -------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def list_symbols():
    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    pattern = re.compile(r"^(?P<symbol>[A-Z]+)-(?P<timeframe>1h|1d)-data\.csv$")
    out = {}
    for f in files:
        m = pattern.match(os.path.basename(f))
        if m:
            out.setdefault(m["symbol"], []).append(m["timeframe"])
    return out


def symbol_display_options(symbols: dict) -> list:
    labels = [(SYMBOL_NAMES.get(sym, sym), sym) for sym in symbols]
    labels.sort(key=lambda x: x[0])
    return [f"{name} ({sym})" for name, sym in labels]


def symbol_from_label(label: str) -> str:
    return label.split("(")[-1].rstrip(")")


@st.cache_data(show_spinner="Loading market data...")
def get_features(symbol: str, timeframe: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, f"{symbol}-{timeframe}-data.csv")
    df = load_and_normalize(path)
    df = build_features(df)
    return df


def apply_lookback(df: pd.DataFrame, lookback: str) -> pd.DataFrame:
    delta = LOOKBACK_TIMEDELTA[lookback]
    if delta is None:
        return df
    cutoff = df["timestamp"].max() - delta
    return df[df["timestamp"] >= cutoff].reset_index(drop=True)


def get_or_train_model(symbol: str, timeframe: str, df: pd.DataFrame):
    model_path = os.path.join(MODEL_DIR, f"{symbol}_{timeframe}_direction.joblib")
    if os.path.exists(model_path):
        return load_direction_model(model_path)
    with st.spinner("Training the AI model for this asset (first time only, then cached)..."):
        return train_direction_model(df, model_path)


def resample_for_display(df: pd.DataFrame, max_bars: int = 300) -> pd.DataFrame:
    """Downsamples an already lookback-filtered OHLC+indicator dataframe so a
    long lookback on a fine-grained timeframe (e.g. Hourly + Last Year =
    ~8,760 bars) still renders as a readable number of candles instead of a
    solid, illegible blob. Buckets consecutive rows together with proper OHLC
    aggregation (first open, max high, min low, last close, summed volume);
    every value shown is still a real computed value at its own timestamp --
    this only picks which rows to plot, it doesn't synthesize anything."""
    n = len(df)
    if n <= max_bars:
        return df
    factor = -(-n // max_bars)  # ceil division
    bucket = np.arange(n) // factor
    agg = {c: "last" for c in df.columns}
    agg.update({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum", "timestamp": "last"})
    return df.groupby(bucket).agg(agg).reset_index(drop=True)


def compute_monthly_returns(equity_curve: pd.Series) -> pd.Series:
    monthly = equity_curve.resample("ME").last()
    return monthly.pct_change().dropna() * 100


def compute_rolling_series(equity_curve: pd.Series, window: int, periods_per_year: int):
    returns = equity_curve.pct_change()
    roll_sharpe = (returns.rolling(window).mean() / returns.rolling(window).std()) * np.sqrt(periods_per_year)
    roll_vol = returns.rolling(window).std() * np.sqrt(periods_per_year) * 100
    return roll_sharpe.dropna(), roll_vol.dropna()


# -------------------------------------------------------------------------- #
# Live data helpers (CoinGecko + alternative.me) -- free public APIs, no key.
# Every function is cached for 60s and fails soft: on any error it returns
# None, and every caller checks for None and renders "Live data unavailable"
# instead of falling back to a fake or stale-looking number.
# -------------------------------------------------------------------------- #
COINGECKO_BASE = "https://api.coingecko.com/api/v3"
FEAR_GREED_URL = "https://api.alternative.me/fng/"


@st.cache_data(ttl=60, show_spinner=False)
def get_live_markets(coingecko_ids: tuple):
    if not coingecko_ids:
        return None
    try:
        resp = requests.get(
            f"{COINGECKO_BASE}/coins/markets",
            params={"vs_currency": "usd", "ids": ",".join(coingecko_ids), "sparkline": "false", "per_page": 250},
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def get_global_market():
    try:
        resp = requests.get(f"{COINGECKO_BASE}/global", timeout=10)
        resp.raise_for_status()
        return resp.json().get("data")
    except Exception:
        return None


@st.cache_data(ttl=60, show_spinner=False)
def get_fear_greed():
    try:
        resp = requests.get(FEAR_GREED_URL, params={"limit": 1}, timeout=10)
        resp.raise_for_status()
        data = resp.json().get("data")
        return data[0] if data else None
    except Exception:
        return None


def live_markets_by_symbol(symbols: list) -> dict:
    """symbols -> {our_symbol: coingecko markets-row dict}, dropping any symbol
    we don't have a CoinGecko id for and returning {} (not a partial fake) if
    the API call itself failed."""
    ids = tuple(sorted({SYMBOL_TO_COINGECKO_ID[s] for s in symbols if s in SYMBOL_TO_COINGECKO_ID}))
    data = get_live_markets(ids)
    if data is None:
        return {}
    by_id = {row["id"]: row for row in data}
    return {s: by_id[SYMBOL_TO_COINGECKO_ID[s]] for s in symbols
            if SYMBOL_TO_COINGECKO_ID.get(s) in by_id}


# -------------------------------------------------------------------------- #
# Chart builders
# -------------------------------------------------------------------------- #
def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Plotly's fillcolor/etc. don't accept 8-digit hex (hex+alpha suffix) -- only
    6-digit hex or rgba()/rgb() strings. This converts a plain '#RRGGBB' color plus
    an alpha fraction (0-1) into the 'rgba(r,g,b,a)' string Plotly actually accepts."""
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def dark_layout(fig, title, height=400):
    C = get_colors()
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=C["text_secondary"]), y=0.99, yanchor="top"),
        # The legend needs real, generous clearance below the x-axis tick
        # labels -- a smaller gap here previously still let the two rows of
        # text visually collide (the legend swatches sat right on top of the
        # date labels). A big fixed bottom margin plus pushing the legend
        # well below it (y=-0.32) guarantees separation regardless of chart
        # height or how many series are in the legend.
        height=height, margin=dict(t=48, b=95, l=10, r=10),
        paper_bgcolor=C["card"], plot_bgcolor=C["card"],
        font=dict(color=C["text"], family="Inter"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.32, yanchor="top", x=0,
                    font=dict(color=C["text_secondary"], size=11)),
        hovermode="x unified",
        # Hover tooltips otherwise use Plotly's own default (a dark navy box)
        # regardless of theme -- fine in dark mode by coincidence, wrong in
        # light mode. Tie it to our own palette.
        hoverlabel=dict(bgcolor=C["elevated"], bordercolor=C["border"], font=dict(color=C["text"], size=12)),
    )
    # fig.update_layout(xaxis=..., yaxis=...) only ever touches the FIRST
    # subplot's axes (literally the objects named "xaxis"/"yaxis") -- on a
    # multi-row candlestick+RSI/MACD/ATR figure, that silently left every
    # row after the first with Plotly's default (much fainter) grid and tick
    # colors, which is why the RSI panel's axis title and tick labels looked
    # washed out. update_xaxes()/update_yaxes() with no row/col apply to
    # every subplot axis instead.
    fig.update_xaxes(gridcolor=C["border"], zeroline=False, tickfont=dict(color=C["text_secondary"]),
                      title_font=dict(color=C["text_secondary"]))
    fig.update_yaxes(gridcolor=C["border"], zeroline=False, tickfont=dict(color=C["text_secondary"]),
                      title_font=dict(color=C["text_secondary"]))
    return fig


def plot_price_with_trades(df, trades, title):
    C = get_colors()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df["close"], mode="lines", name="Price",
                              line=dict(width=1.8, color=C["primary"])))
    if trades:
        entries_x = [t.entry_time for t in trades]
        entries_y = [t.entry_price for t in trades]
        exits_x = [t.exit_time for t in trades if t.exit_price is not None]
        exits_y = [t.exit_price for t in trades if t.exit_price is not None]
        fig.add_trace(go.Scatter(x=entries_x, y=entries_y, mode="markers", name="Buy",
                                  marker=dict(symbol="triangle-up", size=11, color=C["success"])))
        fig.add_trace(go.Scatter(x=exits_x, y=exits_y, mode="markers", name="Sell",
                                  marker=dict(symbol="triangle-down", size=11, color=C["danger"])))
    fig = dark_layout(fig, title, height=460)
    fig.update_xaxes(rangeslider_visible=False)
    fig.update_layout(dragmode="pan")
    return fig


CHART_OVERLAYS = ["SMA 20", "SMA 50", "EMA 12", "EMA 26", "Bollinger Bands"]
CHART_OSCILLATORS = ["RSI", "MACD", "ATR"]


def plot_candlestick(df, overlays: list, oscillators: list, title):
    """Candlestick/OHLC chart from our historical CSVs with toggleable
    technical-indicator overlays -- every series plotted here is a column
    features.py already computes (sma_*, ema_*, bb_upper/lower, rsi_14, macd*,
    atr_14), just exposed as checkboxes instead of buried in an expander."""
    C = get_colors()
    n_osc = len(oscillators)
    rows = 1 + n_osc
    row_heights = [0.55] + [0.45 / n_osc] * n_osc if n_osc else [1.0]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=row_heights)

    fig.add_trace(go.Candlestick(
        x=df["timestamp"], open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        increasing_line_color=C["success"], decreasing_line_color=C["danger"], name="Price",
    ), row=1, col=1)

    overlay_cols = {
        "SMA 20": ("sma_20", C["primary"]), "SMA 50": ("sma_50", C["purple"]),
        "EMA 12": ("ema_12", C["warning"]), "EMA 26": ("ema_26", C["text_secondary"]),
    }
    for label in overlays:
        if label in overlay_cols:
            col, color = overlay_cols[label]
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df[col], mode="lines", name=label,
                                      line=dict(width=1.3, color=color)), row=1, col=1)
        elif label == "Bollinger Bands":
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df["bb_upper"], mode="lines", name="BB Upper",
                                      line=dict(width=1, color=C["text_secondary"], dash="dot")), row=1, col=1)
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df["bb_lower"], mode="lines", name="BB Lower",
                                      line=dict(width=1, color=C["text_secondary"], dash="dot"),
                                      fill="tonexty", fillcolor=hex_to_rgba(C["primary"], 0.05)), row=1, col=1)

    row = 2
    for osc in oscillators:
        if osc == "RSI":
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df["rsi_14"], mode="lines", name="RSI (14)",
                                      line=dict(width=1.3, color=C["primary"])), row=row, col=1)
            fig.add_hline(y=70, line_dash="dot", line_color=C["danger"], row=row, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color=C["success"], row=row, col=1)
            fig.update_yaxes(title_text="RSI (14)", row=row, col=1)
        elif osc == "MACD":
            fig.add_trace(go.Bar(x=df["timestamp"], y=df["macd_hist"], name="MACD Hist", marker_color=C["text_secondary"]), row=row, col=1)
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df["macd"], mode="lines", name="MACD", line=dict(width=1.2, color=C["primary"])), row=row, col=1)
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df["macd_signal"], mode="lines", name="Signal", line=dict(width=1.2, color=C["warning"])), row=row, col=1)
            fig.update_yaxes(title_text="MACD", row=row, col=1)
        elif osc == "ATR":
            fig.add_trace(go.Scatter(x=df["timestamp"], y=df["atr_14"], mode="lines", name="ATR (14)",
                                      line=dict(width=1.3, color=C["warning"]), fill="tozeroy",
                                      fillcolor=hex_to_rgba(C["warning"], 0.1)), row=row, col=1)
            fig.update_yaxes(title_text="ATR (14)", row=row, col=1)
        row += 1

    fig = dark_layout(fig, title, height=440 + 150 * n_osc)
    fig.update_xaxes(rangeslider_visible=False)
    # This chart can carry 5+ overlays/oscillators at once -- rather than
    # keep fighting legend placement as more series get added, drop the
    # legend here entirely. Colors are stable per series and the overlay/
    # indicator picker above the chart already states what's plotted;
    # oscillator panels are self-labeled via their own y-axis title above.
    fig.update_layout(showlegend=False)
    return fig


def plot_equity_vs_benchmark(equity_curve, backtest_df, initial_cash, title):
    """Both series are converted to cumulative % growth from the starting investment
    (not raw dollars) purely for chart readability -- same underlying equity_curve
    and buy&hold data as before, no new computation."""
    C = get_colors()
    bh_units = initial_cash / backtest_df["close"].iloc[0]
    bh_equity = backtest_df.set_index("timestamp")["close"] * bh_units

    strategy_pct = (equity_curve / initial_cash - 1) * 100
    bh_pct = (bh_equity / initial_cash - 1) * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=strategy_pct.index, y=strategy_pct.values, mode="lines", name="Strategy",
        line=dict(color=C["primary"], width=2.5, shape="spline", smoothing=0.4),
        fill="tozeroy", fillcolor=hex_to_rgba(C['primary'], 0.2),
    ))
    fig.add_trace(go.Scatter(
        x=bh_pct.index, y=bh_pct.values, mode="lines", name="Buy & Hold",
        line=dict(color=C["purple"], width=2, dash="dot"),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=C["text_secondary"])),
        height=320, margin=dict(t=44, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C["text"], family="Inter"),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=C["elevated"], bordercolor=C["border"], font=dict(color=C["text"], size=12)),
        xaxis=dict(showgrid=False, tickfont=dict(color=C["text_secondary"], size=10)),
        yaxis=dict(showgrid=True, gridcolor=C["border"], ticksuffix="%",
                    tickfont=dict(color=C["text_secondary"], size=10), zeroline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.18, x=0, font=dict(color=C["text_secondary"], size=11)),
    )
    return fig


def plot_drawdown(equity_curve, title):
    C = get_colors()
    running_max = equity_curve.cummax()
    drawdown = (equity_curve / running_max - 1) * 100
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=drawdown.index, y=drawdown.values, mode="lines", fill="tozeroy",
                              line=dict(color=C["danger"], width=1), fillcolor=hex_to_rgba(C["danger"], 0.13), name="Drawdown %"))
    return dark_layout(fig, title, height=320)


def sparkline_fig(values, color, height=36):
    fig = go.Figure(go.Scatter(y=values, mode="lines", line=dict(color=color, width=1.6)))
    fig.update_layout(
        height=height, margin=dict(t=0, b=0, l=0, r=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False), yaxis=dict(visible=False), showlegend=False,
    )
    return fig


def plot_monthly_returns_heatmap(monthly_returns: pd.Series, title):
    C = get_colors()
    if monthly_returns.empty:
        return None
    df = monthly_returns.to_frame("ret")
    df["year"] = df.index.year
    df["month"] = df.index.strftime("%b")
    pivot = df.pivot_table(index="year", columns="month", values="ret")
    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot = pivot.reindex(columns=[m for m in month_order if m in pivot.columns])
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=pivot.columns, y=pivot.index.astype(str),
        colorscale=[[0, C["danger"]], [0.5, C["elevated"]], [1, C["success"]]],
        zmid=0, colorbar=dict(title="%"),
    ))
    fig = dark_layout(fig, title, height=260)
    # With only a couple of distinct years, Plotly was treating the y-axis as
    # numeric and inventing fractional, comma-formatted tick labels (e.g.
    # "2,023.5") instead of just showing "2022" / "2023" -- force it to treat
    # the years as categories.
    fig.update_yaxes(type="category")
    return fig


def plot_trade_return_distribution(trades, title):
    C = get_colors()
    completed = [t for t in trades if t.return_pct is not None]
    values = [t.return_pct * 100 for t in completed]
    fig = go.Figure(go.Histogram(x=values, marker_color=C["primary"], nbinsx=20))
    fig.add_vline(x=0, line_color=C["text_secondary"], line_dash="dot")
    return dark_layout(fig, title, height=300)


def plot_exposure_timeline(in_market: pd.Series, title):
    C = get_colors()
    fig = go.Figure(go.Scatter(x=in_market.index, y=in_market.astype(int).values, mode="lines",
                                line=dict(color=C["primary"], width=1), fill="tozeroy", fillcolor=hex_to_rgba(C["primary"], 0.13)))
    fig.update_layout(yaxis=dict(tickvals=[0, 1], ticktext=["Flat", "In position"]))
    return dark_layout(fig, title, height=260)


def plot_rolling_line(series, name, color, title):
    fig = go.Figure(go.Scatter(x=series.index, y=series.values, mode="lines", name=name, line=dict(color=color, width=1.6)))
    return dark_layout(fig, title, height=280)


# -------------------------------------------------------------------------- #
# Session state
# -------------------------------------------------------------------------- #
def init_session_state():
    defaults = {
        "active_page": "Dashboard", "strategy_key": "RSI mean-reversion",
        "last_result": None, "theme_mode": "dark",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# -------------------------------------------------------------------------- #
# Nav bar + header
# -------------------------------------------------------------------------- #
def render_nav_bar():
    with card("nav-bar"):
        cols = st.columns([1.7] + [1] * len(NAV_ITEMS) + [0.5])

        with cols[0]:
            st.markdown(
                f'<div class="nav-logo"><span class="brand-mark">{icon("trending_up", 18, "#FFFFFF")}</span>'
                f'<span class="brand-text">{APP_NAME}</span></div>',
                unsafe_allow_html=True,
            )

        for i, name in enumerate(NAV_ITEMS):
            with cols[i + 1]:
                active = st.session_state.active_page == name
                btn_key = f"navactive_{name}" if active else f"nav_{name}"
                if st.button(name, key=btn_key, use_container_width=True):
                    st.session_state.active_page = name
                    st.rerun()

        with cols[-1]:
            is_light = st.session_state.theme_mode == "light"
            if st.button("☀️" if is_light else "🌙", key="theme_toggle", use_container_width=True,
                         help="Switch to dark mode" if is_light else "Switch to light mode"):
                st.session_state.theme_mode = "dark" if is_light else "light"
                st.rerun()


def render_header():
    st.markdown(f'<div class="app-title">{APP_NAME}</div>', unsafe_allow_html=True)
    st.markdown('<div class="app-subtitle">Live markets, historical backtesting, and AI-powered strategy '
                 'evaluation for 18 crypto assets.</div>', unsafe_allow_html=True)


def sync_strategy_from_quick_select(quick_label: str, keys: list):
    for key in keys:
        if PRESET_STRATEGIES[key]["display_name"] == quick_label:
            st.session_state.strategy_key = key
            return


# -------------------------------------------------------------------------- #
# Strategy Lab -- control bar, computation, results
# -------------------------------------------------------------------------- #
def render_strategy_lab_controls(symbols):
    with card("control-bar"):
        st.markdown('<div class="section-title">What would you like to backtest?</div>', unsafe_allow_html=True)

        options = symbol_display_options(symbols)
        default_idx = next((i for i, o in enumerate(options) if o.endswith(f"({DEFAULT_ASSET})")), 0)

        strategy_keys = list(PRESET_STRATEGIES.keys())
        strategy_display_names = [PRESET_STRATEGIES[k]["display_name"] for k in strategy_keys]
        current_display = PRESET_STRATEGIES[st.session_state.strategy_key]["display_name"]

        c1, c2, c3, c4, c5 = st.columns([1.3, 1.1, 1, 1, 1])
        with c1:
            symbol_label = st.selectbox("Asset", options, index=default_idx, key="asset_select")
            symbol = symbol_from_label(symbol_label)
        with c2:
            quick_strategy = st.selectbox("Strategy", strategy_display_names,
                                           index=strategy_display_names.index(current_display))
            sync_strategy_from_quick_select(quick_strategy, strategy_keys)
        with c3:
            lookback = st.selectbox("Time Period", LOOKBACK_OPTIONS,
                                     format_func=lambda x: LOOKBACK_LABELS[x],
                                     index=LOOKBACK_OPTIONS.index("1Y"))
        with c4:
            available_tf = symbols[symbol]
            tf_label_map = {"1d": "Daily", "1h": "Hourly"}
            timeframe_label = st.selectbox("Price Updates", [tf_label_map[t] for t in available_tf])
            timeframe = "1d" if timeframe_label == "Daily" else "1h"
        with c5:
            starting_investment = st.number_input("Starting Investment ($)", value=10_000, step=1_000, min_value=100)

        run_col, _ = st.columns([1, 4])
        run_clicked = run_col.button("Run Backtest", type="primary", use_container_width=True)

        info = PRESET_STRATEGIES[st.session_state.strategy_key]
        st.markdown(f"{info['emoji']} **{info['display_name']}** -- {info['description']} "
                    f"Best for: {info['best_for']}. {risk_pill(info['risk'])}", unsafe_allow_html=True)

    return symbol, lookback, timeframe, starting_investment, run_clicked, info["buy"], info["sell"]


def compute_and_store_result(symbol, display_name, timeframe, lookback, strategy_key, strategy_info,
                              buy_rule, sell_rule, starting_investment, commission_pct, slippage_pct):
    df = get_features(symbol, timeframe)
    is_ai_strategy = "ai_prob_up" in buy_rule or "ai_prob_up" in sell_rule

    if is_ai_strategy:
        model = get_or_train_model(symbol, timeframe, df)
        df_pred = add_ai_predictions(df, model)
        backtest_df = get_out_of_sample_slice(df_pred)
        backtest_df = apply_lookback(backtest_df, lookback)
        oos_note = True
    else:
        backtest_df = df.dropna(subset=["rsi_14", "macd_hist", "bb_upper", "atr_14"]).reset_index(drop=True)
        backtest_df = apply_lookback(backtest_df, lookback)
        oos_note = False

    if len(backtest_df) < 20:
        return None, f"Only {len(backtest_df)} data points in this time period -- too few to analyze. Pick a longer time period."

    try:
        buy_signal = evaluate_condition(backtest_df, buy_rule)
        sell_signal = evaluate_condition(backtest_df, sell_rule)
    except Exception as e:
        return None, f"Could not evaluate this strategy's rule: {e}"

    result = run_backtest(
        backtest_df, buy_signal, sell_signal,
        initial_cash=starting_investment, commission=commission_pct / 100, slippage=slippage_pct / 100,
    )
    risk = compute_risk_metrics(result, backtest_df)

    payload = {
        "symbol": symbol, "display_name": display_name, "timeframe": timeframe, "lookback": lookback,
        "strategy_key": strategy_key, "strategy_info": strategy_info, "starting_investment": starting_investment,
        "result": result, "risk": risk, "backtest_df": backtest_df, "oos_note": oos_note,
        "when": datetime.now().strftime("%H:%M:%S"),
    }
    st.session_state.last_result = payload
    return payload, None


def render_kpi_cards(m: dict, risk: dict, equity_curve, drawdown_series):
    C = get_colors()
    cards = [
        ("Return", f"{m['total_return_pct']:+.1f}%", m["total_return_pct"] >= 0, "vs. buy & hold", equity_curve.values, C["primary"]),
        ("Win Rate", f"{m['win_rate_pct']:.0f}%", m["win_rate_pct"] >= 50, f"{m['n_trades']} trades", None, None),
        ("Sharpe Ratio", f"{m['sharpe_ratio']:.2f}", m["sharpe_ratio"] >= 1, "risk-adjusted", None, None),
        ("Sortino Ratio", f"{risk['sortino_ratio']:.2f}", risk["sortino_ratio"] >= 1, "downside-adjusted", None, None),
        ("Risk Score", risk["risk_label"], risk["risk_label"] == "Low", f"{risk['risk_score']}/100", None, None),
        ("Profit Factor", f"{m['profit_factor']:.2f}x" if np.isfinite(m["profit_factor"]) else "∞", m["profit_factor"] >= 1, "gains vs. losses", None, None),
        ("Max Drawdown", f"{m['max_drawdown_pct']:.1f}%", m["max_drawdown_pct"] >= -30, "worst decline", drawdown_series.values, C["danger"]),
        ("Trades", f"{m['n_trades']}", None, f"{m['win_rate_pct']:.0f}% won", None, None),
    ]
    row1, row2 = st.columns(4), st.columns(4)
    cols = row1 + row2
    for col, (label, value, good, sub, spark_data, spark_color) in zip(cols, cards):
        color = C["text_secondary"] if good is None else (C["success"] if good else C["danger"])
        with col, card("kpi-card"):
            st.markdown(f"""
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" style="color:{color};">{value}</div>
            <div class="kpi-sub muted">{sub}</div>
            """, unsafe_allow_html=True)
            if spark_data is not None and len(spark_data) > 1:
                st.plotly_chart(sparkline_fig(spark_data, spark_color), use_container_width=True,
                                 config={"displayModeBar": False}, key=f"kpi_spark_{label}")


def render_html_table(df: pd.DataFrame, max_height: int = 320):
    """st.dataframe's grid is a separate web component that doesn't follow
    our CSS theme (it kept rendering as a dark table even on the light
    background) -- render trade history as a plain HTML table styled with
    our own theme colors instead, so light/dark mode both look right."""
    C = get_colors()
    thead = "".join(f"<th>{c}</th>" for c in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        cells = "".join(f"<td>{'' if pd.isna(v) else v}</td>" for v in row)
        body_rows.append(f"<tr>{cells}</tr>")
    st.markdown(
        f'<div style="max-height:{max_height}px; overflow:auto; border:1px solid {C["border"]}; border-radius:12px;">'
        f'<table class="themed-table"><thead><tr>{thead}</tr></thead><tbody>{"".join(body_rows)}</tbody></table>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_trade_history(trades):
    with card("glass-card"):
        st.markdown(f'<div class="section-title">{icon("clock", 18)} Trade History ({len(trades)} trades)</div>', unsafe_allow_html=True)
        if trades:
            rows = []
            for t in trades:
                holding = (t.exit_time - t.entry_time) if t.exit_time else None
                pnl = (t.exit_price - t.entry_price) if t.exit_price else None
                rows.append({
                    "Entry Date": t.entry_time, "Exit Date": t.exit_time,
                    "Buy Price": round(t.entry_price, 4), "Sell Price": round(t.exit_price, 4) if t.exit_price else None,
                    "PnL": round(pnl, 4) if pnl is not None else None,
                    "Return %": round(t.return_pct * 100, 2) if t.return_pct is not None else None,
                    "Holding Period": str(holding) if holding is not None else None,
                    "Exit Reason": "Sell signal" if t.exit_price else "Open",
                    "Status": "Win" if (t.return_pct or 0) > 0 else "Loss",
                })
            trades_df = pd.DataFrame(rows)
            render_html_table(trades_df)
            st.download_button("Export trades (CSV)", trades_df.to_csv(index=False).encode("utf-8"),
                                "trades.csv", "text/csv")
        else:
            st.caption("No completed trades in this period.")


def render_strategy_lab_results(payload):
    result, risk = payload["result"], payload["risk"]
    backtest_df, strategy_info = payload["backtest_df"], payload["strategy_info"]

    if payload["oos_note"]:
        st.info("The AI Strategy is tested only on data the model never trained on (out-of-sample), "
                "so this reflects genuine, unseen performance rather than an inflated in-sample number.")

    running_max = result.equity_curve.cummax()
    drawdown_series = (result.equity_curve / running_max - 1) * 100

    period_note = f"{backtest_df['timestamp'].min().date()} to {backtest_df['timestamp'].max().date()}"
    st.markdown(
        f'<span class="badge">{payload["display_name"]}</span>'
        f'<span class="badge">{strategy_info["emoji"]} {strategy_info["display_name"]}</span>'
        f'<span class="badge">{LOOKBACK_LABELS[payload["lookback"]]}</span>'
        f'<span class="muted" style="font-size:13px;"> &nbsp; {period_note} · {len(backtest_df)} data points</span>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="stack-gap"></div>', unsafe_allow_html=True)

    render_kpi_cards(result.metrics, risk, result.equity_curve, drawdown_series)
    st.markdown('<div class="stack-gap"></div>', unsafe_allow_html=True)

    with card("glass-card"):
        st.plotly_chart(plot_price_with_trades(backtest_df, result.trades, "Price with Buy/Sell markers"),
                         use_container_width=True)

    c1, c2 = st.columns(2)
    with c1, card("glass-card"):
        st.plotly_chart(plot_equity_vs_benchmark(result.equity_curve, backtest_df, payload["starting_investment"], "Equity Curve"),
                         use_container_width=True)
    with c2, card("glass-card"):
        st.plotly_chart(plot_drawdown(result.equity_curve, "Drawdown"), use_container_width=True)

    render_trade_history(result.trades)


def page_strategy_lab(symbols):
    symbol, lookback, timeframe, starting_investment, run_clicked, buy_rule, sell_rule = \
        render_strategy_lab_controls(symbols)
    display_name = SYMBOL_NAMES.get(symbol, symbol)
    strategy_info = PRESET_STRATEGIES[st.session_state.strategy_key]

    if run_clicked:
        payload, error = compute_and_store_result(
            symbol, display_name, timeframe, lookback, st.session_state.strategy_key, strategy_info,
            buy_rule, sell_rule, starting_investment, DEFAULT_COMMISSION_PCT, DEFAULT_SLIPPAGE_PCT,
        )
        if error:
            st.error(error)
        else:
            render_strategy_lab_results(payload)
    elif st.session_state.last_result is not None:
        render_strategy_lab_results(st.session_state.last_result)
    else:
        st.info("Configure your backtest above and click **Run Backtest** to see results here.")


# -------------------------------------------------------------------------- #
# Dashboard
# -------------------------------------------------------------------------- #
def render_global_stats_row():
    g = get_global_market()
    fng = get_fear_greed()
    cols = st.columns(5)
    with cols[0]:
        stat_card("Total Market Cap", format_compact_currency(g["total_market_cap"]["usd"]) if g else "Live data unavailable")
    with cols[1]:
        stat_card("24h Volume", format_compact_currency(g["total_volume"]["usd"]) if g else "Live data unavailable")
    with cols[2]:
        stat_card("BTC Dominance", f"{g['market_cap_percentage']['btc']:.1f}%" if g else "Live data unavailable")
    with cols[3]:
        stat_card("ETH Dominance", f"{g['market_cap_percentage']['eth']:.1f}%" if g else "Live data unavailable")
    with cols[4]:
        C = get_colors()
        with card("kpi-card"):
            st.markdown('<div class="kpi-label">Fear & Greed Index</div>', unsafe_allow_html=True)
            if fng is None:
                st.caption("Live data unavailable")
            else:
                value = int(fng["value"])
                color = C["danger"] if value < 40 else (C["warning"] if value < 60 else C["success"])
                st.markdown(f'<div class="kpi-value" style="color:{color};">{value}</div>'
                            f'<div class="kpi-sub muted">{fng["value_classification"]}</div>', unsafe_allow_html=True)
                st.markdown(progress_bar(value, color), unsafe_allow_html=True)


def render_portfolio_value_card(payload):
    C = get_colors()
    m = payload["result"].metrics
    color = C["success"] if m["total_return_pct"] >= 0 else C["danger"]
    with card("dash-card"):
        st.markdown(f"""
            <div class="dash-card-title">Portfolio value</div>
            <div class="stat-label">Final equity &middot; {payload['display_name']}</div>
            <div class="stat-value">${m['final_equity']:,.2f}</div>
            <div class="stat-caption" style="color:{color}; font-weight:700; margin-bottom:16px;">{m['total_return_pct']:+.2f}% this run</div>
            <div style="border-top:1px solid {C['border']}; padding-top:12px; display:flex; justify-content:space-between;">
                <div>
                    <div class="stat-label" style="margin-bottom:2px;">Win rate</div>
                    <div class="stat-value-sm">{m['win_rate_pct']:.0f}%</div>
                </div>
                <div>
                    <div class="stat-label" style="margin-bottom:2px;">Trades</div>
                    <div class="stat-value-sm">{m['n_trades']}</div>
                </div>
                <div>
                    <div class="stat-label" style="margin-bottom:2px;">Sharpe</div>
                    <div class="stat-value-sm">{m['sharpe_ratio']:.2f}</div>
                </div>
            </div>
        """, unsafe_allow_html=True)


def plot_top_movers_bar(rows: list, color: str, title: str):
    """Labels used to sit 'outside' the bar end -- for a losing (negative)
    bar that means further left, landing directly on top of the y-axis
    symbol labels (also on the left), which is why gainers/losers looked
    like garbled overlapping text. Drop the on-bar text entirely; the
    symbol is already the y-axis tick, and name/price/change show on hover."""
    labels = [r["symbol"] for r in rows]
    values = [r["change"] for r in rows]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker_color=color,
        customdata=[[r["name"], r["price"]] for r in rows],
        hovertemplate="%{customdata[0]} (%{y})<br>$%{customdata[1]:,.2f}<br>%{x:+.1f}%<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(ticksuffix="%")
    fig.update_layout(showlegend=False)
    return dark_layout(fig, title, height=260)


def render_top_movers(all_symbols: list):
    with card("glass-card"):
        st.markdown('<div class="section-title">Top Gainers / Losers (tracked assets, 24h)</div>', unsafe_allow_html=True)
        market_map = live_markets_by_symbol(all_symbols)
        if not market_map:
            st.warning("Live data unavailable -- CoinGecko API unreachable or rate-limited.")
            return
        rows = [
            {"symbol": s, "name": SYMBOL_NAMES.get(s, s), "price": d.get("current_price"),
             "change": d.get("price_change_percentage_24h")}
            for s, d in market_map.items() if d.get("price_change_percentage_24h") is not None
        ]
        rows.sort(key=lambda r: r["change"], reverse=True)
        gainers, losers = rows[:5], rows[-5:][::-1]

        C = get_colors()
        c1, c2 = st.columns(2)
        for col, label, subset, color in [(c1, "Top Gainers", gainers, C["success"]), (c2, "Top Losers", losers, C["danger"])]:
            with col:
                st.plotly_chart(plot_top_movers_bar(subset, color, label), use_container_width=True)
                st.caption(" · ".join(f"{r['symbol']} {r['name']} ${r['price']:,.2f}" for r in subset))


def page_dashboard(symbols):
    render_global_stats_row()
    st.markdown('<div class="stack-gap"></div>', unsafe_allow_html=True)

    payload = st.session_state.last_result
    c1, c2 = st.columns([1, 1.6])
    with c1:
        if payload is not None:
            render_portfolio_value_card(payload)
            if st.button("Open in Strategy Lab", use_container_width=True):
                st.session_state.active_page = "Strategy Lab"
                st.rerun()
        else:
            with card("dash-card"):
                st.markdown('<div class="dash-card-title">Portfolio</div>', unsafe_allow_html=True)
                st.write("Run a backtest in **Strategy Lab** to see your simulated portfolio value and P&L here.")
                if st.button("Go to Strategy Lab", type="primary", use_container_width=True):
                    st.session_state.active_page = "Strategy Lab"
                    st.rerun()
    with c2:
        render_top_movers(list(symbols.keys()))


# -------------------------------------------------------------------------- #
# Charts
# -------------------------------------------------------------------------- #
def page_charts(symbols):
    with card("control-bar"):
        st.markdown(f'<div class="section-title">{icon("bar_chart", 18)} Charts</div>', unsafe_allow_html=True)
        options = symbol_display_options(symbols)
        default_idx = next((i for i, o in enumerate(options) if o.endswith(f"({DEFAULT_ASSET})")), 0)

        c1, c2, c3 = st.columns([1.4, 1, 1])
        with c1:
            symbol_label = st.selectbox("Asset", options, index=default_idx, key="charts_asset_select")
            symbol = symbol_from_label(symbol_label)
        with c2:
            available_tf = symbols[symbol]
            tf_label_map = {"1d": "Daily", "1h": "Hourly"}
            timeframe_label = st.selectbox("Price Updates", [tf_label_map[t] for t in available_tf], key="charts_tf")
            timeframe = "1d" if timeframe_label == "Daily" else "1h"
        with c3:
            lookback = st.selectbox("Time Period", LOOKBACK_OPTIONS, format_func=lambda x: LOOKBACK_LABELS[x],
                                     index=LOOKBACK_OPTIONS.index("1Y"), key="charts_lookback")

        c4, c5 = st.columns(2)
        with c4:
            overlays = render_toggle_group("Overlays (price panel)", CHART_OVERLAYS, "chart_overlays", ["SMA 20", "Bollinger Bands"])
        with c5:
            oscillators = render_toggle_group("Indicator panels", CHART_OSCILLATORS, "chart_oscillators", ["RSI"])

    display_name = SYMBOL_NAMES.get(symbol, symbol)
    df = get_features(symbol, timeframe)
    view_df = apply_lookback(df, lookback).dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    display_df = resample_for_display(view_df)

    with card("glass-card"):
        if len(view_df) < 2:
            st.caption("Not enough data points in this time period -- try a wider one.")
        else:
            st.plotly_chart(plot_candlestick(display_df, overlays, oscillators, f"{display_name} ({symbol}) -- {LOOKBACK_LABELS[lookback]}"),
                             use_container_width=True)


# -------------------------------------------------------------------------- #
# Risk & Performance -- merges the old Risk Analytics + Analytics pages,
# both computed from the most recent Strategy Lab run.
# -------------------------------------------------------------------------- #
def page_risk_performance():
    payload = st.session_state.last_result
    with card("glass-card"):
        st.markdown(f'<div class="section-title">{icon("pie_chart", 18)} Risk & Performance</div>', unsafe_allow_html=True)
        if payload is None:
            st.write("Run a backtest on the **Strategy Lab** page first -- this page is computed from your most recent result.")
            return

    C = get_colors()
    result, risk, backtest_df = payload["result"], payload["risk"], payload["backtest_df"]
    trades = result.trades

    with card("glass-card"):
        score_color = {"Low": C["success"], "Medium": C["warning"], "High": C["danger"]}[risk["risk_label"]]
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"""
            <div style="text-align:center; padding: 8px;">
                <div class="stat-label" style="text-align:center;">Overall Risk Score</div>
                <div style="font-size:38px; font-weight:800; line-height:1.1; color:{score_color}; margin-bottom:8px;">{risk['risk_score']}</div>
                {risk_pill(risk['risk_label'])}
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.markdown("**Volatility**")
            st.markdown(progress_bar(min(risk["volatility_pct"], 100), C["warning"]), unsafe_allow_html=True)
            st.caption(f"{risk['volatility_pct']}% annualized")

            exposure = risk["market_exposure_pct"]
            st.markdown("**Portfolio Heat (exposure)**")
            st.markdown(progress_bar(exposure if exposure is not None else 0, C["primary"]), unsafe_allow_html=True)
            st.caption(f"{exposure}% of the period" if exposure is not None else "n/a")

        cols = st.columns(4)
        cols[0].metric("Sortino", risk["sortino_ratio"])
        cols[1].metric("Calmar", risk["calmar_ratio"])
        cols[2].metric("VaR (95%)", f"{risk['value_at_risk_95_pct']}%")
        cols[3].metric("Beta vs B&H", risk["beta_vs_buy_hold"] if risk["beta_vs_buy_hold"] is not None else "n/a")

        completed = [t for t in trades if t.return_pct is not None]
        losses = [t.return_pct for t in completed if t.return_pct <= 0]
        avg_trade_risk = f"{np.mean(losses) * 100:.2f}%" if losses else "n/a"
        st.caption(f"Worst losing streak: {risk['max_consecutive_losses']} trades in a row · "
                   f"Average losing trade: {avg_trade_risk}")

    monthly = compute_monthly_returns(result.equity_curve)
    heat_fig = plot_monthly_returns_heatmap(monthly, "Monthly Returns (%)")
    if heat_fig is not None:
        with card("glass-card"):
            st.plotly_chart(heat_fig, use_container_width=True)

    delta = backtest_df["timestamp"].iloc[1] - backtest_df["timestamp"].iloc[0] if len(backtest_df) > 1 else pd.Timedelta(days=1)
    periods_per_year = 24 * 365 if delta <= pd.Timedelta(hours=1) else 365
    window = 24 * 7 if delta <= pd.Timedelta(hours=1) else 30
    roll_sharpe, roll_vol = compute_rolling_series(result.equity_curve, window, periods_per_year)

    c1, c2 = st.columns(2)
    with c1, card("glass-card"):
        if len(roll_sharpe):
            st.plotly_chart(plot_rolling_line(roll_sharpe, "Rolling Sharpe", C["primary"], "Rolling Sharpe Ratio"), use_container_width=True)
        else:
            st.caption("Not enough data points for a rolling Sharpe series.")
    with c2, card("glass-card"):
        if len(roll_vol):
            st.plotly_chart(plot_rolling_line(roll_vol, "Rolling Volatility", C["warning"], "Rolling Volatility (%)"), use_container_width=True)
        else:
            st.caption("Not enough data points for a rolling volatility series.")

    c1, c2 = st.columns(2)
    with c1, card("glass-card"):
        st.plotly_chart(plot_trade_return_distribution(trades, "Trade Return Distribution"), use_container_width=True)
    with c2, card("glass-card"):
        if result.in_market is not None:
            st.plotly_chart(plot_exposure_timeline(result.in_market, "Exposure Timeline"), use_container_width=True)
        else:
            st.caption("Exposure data unavailable for this run.")

    with card("glass-card"):
        st.markdown("#### Performance Breakdown")
        m = result.metrics
        items = list(m.items())
        for row_start in range(0, len(items), 4):
            row_cols = st.columns(4)
            for col, (k, v) in zip(row_cols, items[row_start:row_start + 4]):
                label = k.replace("_pct", "").replace("_", " ").title()
                if isinstance(v, bool):
                    val_str = str(v)
                elif isinstance(v, float):
                    val_str = f"{v:,.2f}{'%' if '_pct' in k else ''}"
                elif isinstance(v, int):
                    val_str = f"{v:,}"
                else:
                    val_str = str(v)
                with col:
                    st.markdown(f"""
                    <div class="stat-label" style="margin-top:{0 if row_start == 0 else 14}px;">{label}</div>
                    <div class="stat-value-sm">{val_str}</div>
                    """, unsafe_allow_html=True)


# -------------------------------------------------------------------------- #
# Main
# -------------------------------------------------------------------------- #
def main():
    init_session_state()
    inject_theme()

    symbols = list_symbols()
    if not symbols:
        st.error(f"No data files found in {DATA_DIR}/.")
        return

    render_nav_bar()
    render_header()

    page = st.session_state.active_page
    if page == "Dashboard":
        page_dashboard(symbols)
    elif page == "Charts":
        page_charts(symbols)
    elif page == "Strategy Lab":
        page_strategy_lab(symbols)
    elif page == "Risk & Performance":
        page_risk_performance()


if __name__ == "__main__":
    main()
