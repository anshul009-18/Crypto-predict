"""
Core backtest simulation: long-only, one position at a time, fills at next bar's
open (avoids look-ahead bias -- you can't trade on the same bar's signal at
that bar's own close).
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Trade:
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp = None
    exit_price: float = None

    @property
    def return_pct(self):
        if self.exit_price is None:
            return None
        return (self.exit_price - self.entry_price) / self.entry_price


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: list
    metrics: dict = field(default_factory=dict)
    in_market: pd.Series = None   # bool per bar: was a position open during this bar


def run_backtest(
    df: pd.DataFrame,
    buy_signal: pd.Series,
    sell_signal: pd.Series,
    initial_cash: float = 10_000.0,
    commission: float = 0.001,   # 0.1% per side, adjust to match your exchange
    slippage: float = 0.0005,    # 0.05% adverse fill assumption
) -> BacktestResult:
    df = df.reset_index(drop=True)
    buy_signal = buy_signal.reindex(df.index, fill_value=False).astype(bool)
    sell_signal = sell_signal.reindex(df.index, fill_value=False).astype(bool)

    cash = initial_cash
    position = 0.0          # units of the asset held
    open_trade = None
    trades = []
    equity = np.empty(len(df))
    in_market = np.empty(len(df), dtype=bool)

    for i in range(len(df)):
        price_open = df["open"].iloc[i]
        price_close = df["close"].iloc[i]

        # Fill on THIS bar's open based on signal generated at the END of the
        # PREVIOUS bar -- i.e. buy_signal.iloc[i-1] triggers a fill at bar i's open.
        if i > 0:
            if position == 0 and buy_signal.iloc[i - 1]:
                fill_price = price_open * (1 + slippage)
                units = (cash * (1 - commission)) / fill_price
                position = units
                cash = 0.0
                open_trade = Trade(entry_time=df["timestamp"].iloc[i], entry_price=fill_price)

            elif position > 0 and sell_signal.iloc[i - 1]:
                fill_price = price_open * (1 - slippage)
                proceeds = position * fill_price * (1 - commission)
                cash = proceeds
                position = 0.0
                open_trade.exit_time = df["timestamp"].iloc[i]
                open_trade.exit_price = fill_price
                trades.append(open_trade)
                open_trade = None

        equity[i] = cash + position * price_close
        in_market[i] = position > 0

    # close any still-open position at the final bar's close, marked-to-market
    if position > 0 and open_trade is not None:
        open_trade.exit_time = df["timestamp"].iloc[-1]
        open_trade.exit_price = df["close"].iloc[-1]
        trades.append(open_trade)

    equity_curve = pd.Series(equity, index=df["timestamp"])
    in_market_series = pd.Series(in_market, index=df["timestamp"])
    metrics = compute_metrics(equity_curve, trades, df)
    return BacktestResult(equity_curve=equity_curve, trades=trades, metrics=metrics, in_market=in_market_series)


def compute_metrics(equity_curve: pd.Series, trades: list, df: pd.DataFrame) -> dict:
    initial = equity_curve.iloc[0]
    final = equity_curve.iloc[-1]
    total_return = final / initial - 1

    returns = equity_curve.pct_change().dropna()
    n_periods_per_year = _infer_annualization(df)
    if returns.std() > 0:
        sharpe = (returns.mean() / returns.std()) * np.sqrt(n_periods_per_year)
    else:
        sharpe = 0.0

    running_max = equity_curve.cummax()
    drawdown = equity_curve / running_max - 1
    max_drawdown = drawdown.min()

    completed = [t for t in trades if t.exit_price is not None]
    n_trades = len(completed)
    wins = [t for t in completed if t.return_pct > 0]
    win_rate = len(wins) / n_trades if n_trades else 0.0
    avg_trade_return = np.mean([t.return_pct for t in completed]) if n_trades else 0.0

    gross_profit = sum(t.return_pct for t in wins) if wins else 0.0
    losses = [t for t in completed if t.return_pct <= 0]
    gross_loss = abs(sum(t.return_pct for t in losses)) if losses else 1e-9
    profit_factor = gross_profit / gross_loss if gross_loss else float("inf")

    buy_hold_return = df["close"].iloc[-1] / df["close"].iloc[0] - 1

    return {
        "total_return_pct": round(total_return * 100, 2),
        "buy_hold_return_pct": round(buy_hold_return * 100, 2),
        "sharpe_ratio": round(sharpe, 2),
        "max_drawdown_pct": round(max_drawdown * 100, 2),
        "n_trades": n_trades,
        "win_rate_pct": round(win_rate * 100, 2),
        "avg_trade_return_pct": round(avg_trade_return * 100, 2),
        "profit_factor": round(profit_factor, 2),
        "final_equity": round(final, 2),
    }


def _infer_annualization(df: pd.DataFrame) -> int:
    if len(df) < 2:
        return 252
    delta = (df["timestamp"].iloc[1] - df["timestamp"].iloc[0])
    if delta <= pd.Timedelta(hours=1):
        return 24 * 365
    return 365
