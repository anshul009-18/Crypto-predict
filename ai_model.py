"""
Train and load the AI direction model used by the "AI model signal" strategy.
This is the same approach as the standalone XGBoost trainer, wrapped so the
backtester/dashboard can call it directly.
"""
import os

import joblib
import pandas as pd
from xgboost import XGBClassifier

from features import FEATURE_COLS


def time_split(df: pd.DataFrame, train_frac=0.7, val_frac=0.15, embargo=5):
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    train = df.iloc[:train_end]
    val = df.iloc[train_end + embargo: val_end]
    test = df.iloc[val_end + embargo:]
    return train, val, test


def train_direction_model(df: pd.DataFrame, model_path: str) -> XGBClassifier:
    """df must already have FEATURE_COLS + target_direction (see features.build_features)."""
    df = df.dropna(subset=FEATURE_COLS + ["target_direction"]).reset_index(drop=True)
    train, val, _ = time_split(df)

    clf = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=1.0,
        eval_metric="logloss",
        early_stopping_rounds=30,
    )
    clf.fit(
        train[FEATURE_COLS], train["target_direction"],
        eval_set=[(val[FEATURE_COLS], val["target_direction"])],
        verbose=False,
    )
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(clf, model_path)
    return clf


def load_direction_model(model_path: str) -> XGBClassifier:
    return joblib.load(model_path)


def get_out_of_sample_slice(df: pd.DataFrame) -> pd.DataFrame:
    """The AI strategy must ONLY ever be backtested on this slice.

    The model is fit on the train+val portion of the data (see train_direction_model).
    Backtesting it on those same rows produces wildly inflated, meaningless results
    (in-sample bias) -- confirmed empirically: on XBTUSD daily, the in-sample backtest
    showed ~200,000% return, while the honest out-of-sample test showed the model
    barely trades and has no real edge. Always use this function before running the
    AI-signal strategy through run_backtest().
    """
    df = df.dropna(subset=FEATURE_COLS + ["target_direction"]).reset_index(drop=True)
    _, _, test = time_split(df)
    return test.reset_index(drop=True)


def add_ai_predictions(df: pd.DataFrame, model: XGBClassifier) -> pd.DataFrame:
    """Adds an `ai_prob_up` column: predicted probability the NEXT bar closes higher.
    Rows without enough history for the indicators (NaN features) get 0.5 (neutral)."""
    out = df.copy()
    valid = out[FEATURE_COLS].notna().all(axis=1)
    out["ai_prob_up"] = 0.5
    if valid.any():
        out.loc[valid, "ai_prob_up"] = model.predict_proba(out.loc[valid, FEATURE_COLS])[:, 1]
    return out
