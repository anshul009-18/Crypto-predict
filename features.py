"""
Data loading + feature engineering shared by the trainer and the backtester.
"""
import numpy as np
import pandas as pd


def load_and_normalize(path: str) -> pd.DataFrame:
    """Load one symbol's CSV and fix the two data-quality issues found during EDA:
    1. Some files use `Date` + a stray index column instead of `timestamp`.
    2. Many rows have open/close falling outside [low, high] -- recompute the
       true high/low envelope of each bar.
    """
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    if "Date" in df.columns and "timestamp" not in df.columns:
        df = df.rename(columns={"Date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.sort_values("timestamp").drop_duplicates(subset="timestamp").reset_index(drop=True)

    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    return df


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds technical-indicator columns used both for strategy rules (RSI, MACD,
    SMA crossovers, Bollinger, ATR) and for the AI model's feature set."""
    out = df.copy()
    close = out["close"]

    for lag in [1, 2, 3, 5, 10]:
        out[f"ret_lag_{lag}"] = close.pct_change(lag)

    for window in [5, 10, 20, 50]:
        out[f"sma_{window}"] = close.rolling(window).mean()
        out[f"close_over_sma_{window}"] = close / out[f"sma_{window}"] - 1

    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()
    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    out["rsi_14"] = rsi(close, 14)
    out["roc_10"] = close.pct_change(10)

    out["ret_1"] = close.pct_change(1)
    out["vol_10"] = out["ret_1"].rolling(10).std()
    out["vol_30"] = out["ret_1"].rolling(30).std()

    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_upper"] = bb_mid + 2 * bb_std
    out["bb_lower"] = bb_mid - 2 * bb_std
    out["bb_width"] = (4 * bb_std) / bb_mid

    tr = pd.concat([
        out["high"] - out["low"],
        (out["high"] - close.shift()).abs(),
        (out["low"] - close.shift()).abs(),
    ], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean()

    out["volume_z_20"] = (out["volume"] - out["volume"].rolling(20).mean()) / out["volume"].rolling(20).std()
    out["trades_z_20"] = (out["trades"] - out["trades"].rolling(20).mean()) / out["trades"].rolling(20).std()

    out["dow"] = out["timestamp"].dt.dayofweek
    out["hour"] = out["timestamp"].dt.hour

    out["target_return"] = close.pct_change().shift(-1)
    out["target_direction"] = (out["target_return"] > 0).astype(int)

    return out


FEATURE_COLS = [
    "ret_lag_1", "ret_lag_2", "ret_lag_3", "ret_lag_5", "ret_lag_10",
    "close_over_sma_5", "close_over_sma_10", "close_over_sma_20", "close_over_sma_50",
    "macd", "macd_signal", "macd_hist",
    "rsi_14", "roc_10",
    "vol_10", "vol_30", "bb_width", "atr_14",
    "volume_z_20", "trades_z_20",
    "dow", "hour",
]
