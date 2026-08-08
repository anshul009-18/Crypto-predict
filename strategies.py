"""
Strategy definitions for the backtester.

Each strategy has:
  - a technical `buy`/`sell` condition (pandas-eval-compatible expression over
    columns produced by features.py, plus `ai_prob_up` for the AI strategy)
  - plain-English metadata for the UI (card title, emoji, "how it works",
    best/avoid market conditions, risk label) so beginners never have to know
    what "RSI" or "MACD" mean unless they open Advanced.

Using DataFrame.eval() instead of Python's eval() keeps this reasonably safe:
it only has access to the dataframe's own columns, not builtins or arbitrary
Python objects, so a user typing a rule can't execute arbitrary code.
"""

PRESET_STRATEGIES = {
    "RSI mean-reversion": {
        "display_name": "Buy the Dip",
        "emoji": "\U0001F7E6",
        "description": "Buy when oversold (RSI < 30), sell when overbought (RSI > 70).",
        "summary": "Buys after prices fall sharply, sells after they recover.",
        "how_it_works": [
            "Buys after a significant, fast price drop",
            "Sells once the price recovers back toward normal",
        ],
        "best_for": "Sideways / range-bound markets",
        "avoid": "Strong, sustained downtrends",
        "risk": "Medium",
        "buy": "rsi_14 < 30",
        "sell": "rsi_14 > 70",
    },
    "SMA crossover (10/50)": {
        "display_name": "Trend Following",
        "emoji": "\U0001F7E9",
        "description": "Buy when price crosses above the 50-day SMA, sell when it crosses below.",
        "summary": "Buys when a new upward trend forms, sells when it breaks down.",
        "how_it_works": [
            "Buys once price establishes a clear upward trend",
            "Sells once that trend reverses",
        ],
        "best_for": "Strong bull markets with sustained trends",
        "avoid": "Choppy, sideways markets (frequent false signals)",
        "risk": "Low",
        "buy": "close_over_sma_10 > 0 and close_over_sma_50 > 0",
        "sell": "close_over_sma_10 < 0 and close_over_sma_50 < 0",
    },
    "MACD crossover": {
        "display_name": "Momentum",
        "emoji": "\U0001F7E8",
        "description": "Buy when MACD crosses above its signal line, sell when it crosses below.",
        "summary": "Follows shifts in price momentum as they happen.",
        "how_it_works": [
            "Buys when upward momentum starts building",
            "Sells when momentum turns negative",
        ],
        "best_for": "Markets with clear momentum swings",
        "avoid": "Very quiet, low-volatility markets",
        "risk": "Medium",
        "buy": "macd_hist > 0",
        "sell": "macd_hist < 0",
    },
    "Bollinger Band breakout": {
        "display_name": "Volatility Breakout",
        "emoji": "\U0001F7EB",
        "description": "Buy when price closes below the lower band (mean reversion), sell above the upper band.",
        "summary": "Buys extreme dips relative to recent volatility, sells extreme spikes.",
        "how_it_works": [
            "Buys when price moves unusually far below its recent range",
            "Sells when price moves unusually far above its recent range",
        ],
        "best_for": "Range-bound markets with stable volatility",
        "avoid": "Markets breaking out into a new sustained trend",
        "risk": "Medium",
        "buy": "close < bb_lower",
        "sell": "close > bb_upper",
    },
    "AI model signal": {
        "display_name": "AI Strategy",
        "emoji": "\U0001F7EA",
        "description": "Buy when the trained XGBoost model's predicted probability of an up-move exceeds 0.55, "
                        "sell when it drops below 0.45.",
        "summary": "Uses a machine-learning model trained on this asset's price history to time entries and exits.",
        "how_it_works": [
            "A model trained on historical patterns estimates the odds of the price rising",
            "Buys when the model is confident of a rise, sells when it isn't",
        ],
        "best_for": "Any market -- adapts to whatever patterns the model learned",
        "avoid": "Assets with very little price history (model has little to learn from)",
        "risk": "Adaptive",
        "buy": "ai_prob_up > 0.55",
        "sell": "ai_prob_up < 0.45",
    },
}


def evaluate_condition(df, expression: str):
    """Safely evaluate a rule string against the dataframe's columns."""
    if not expression or not expression.strip():
        raise ValueError("Empty rule.")
    return df.eval(expression, engine="python")
