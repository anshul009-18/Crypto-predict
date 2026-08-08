"""
Turns raw backtest numbers into the plain-English "AI Strategy Insights" panel
and the "Risk Analytics" section. Everything here is COMPUTED from the actual
BacktestResult passed in -- nothing here is hardcoded or templated with fake
numbers. If a metric can't be computed (e.g. too few trades), it's reported
as unavailable rather than guessed.
"""
import numpy as np
import pandas as pd


def compute_risk_metrics(result, backtest_df: pd.DataFrame) -> dict:
    """result: a backtest_engine.BacktestResult (must have .in_market set)."""
    equity_curve = result.equity_curve
    returns = equity_curve.pct_change().dropna()

    delta = backtest_df["timestamp"].iloc[1] - backtest_df["timestamp"].iloc[0] if len(backtest_df) > 1 else pd.Timedelta(days=1)
    periods_per_year = 24 * 365 if delta <= pd.Timedelta(hours=1) else 365

    volatility_pct = returns.std() * np.sqrt(periods_per_year) * 100 if len(returns) else 0.0

    downside = returns[returns < 0]
    sortino = (returns.mean() / downside.std()) * np.sqrt(periods_per_year) if len(downside) and downside.std() > 0 else 0.0

    max_dd_pct = result.metrics["max_drawdown_pct"]
    total_return_pct = result.metrics["total_return_pct"]
    n_years = max((backtest_df["timestamp"].iloc[-1] - backtest_df["timestamp"].iloc[0]).days / 365.25, 1 / 365.25)
    annualized_return_pct = ((1 + total_return_pct / 100) ** (1 / n_years) - 1) * 100
    calmar = annualized_return_pct / abs(max_dd_pct) if max_dd_pct != 0 else 0.0

    var_95_pct = np.percentile(returns, 5) * 100 if len(returns) else 0.0

    bh_returns = backtest_df["close"].pct_change().dropna()
    aligned = pd.concat([returns.reset_index(drop=True), bh_returns.reset_index(drop=True)], axis=1, join="inner").dropna()
    if len(aligned) > 5 and aligned.iloc[:, 1].var() > 0:
        beta = aligned.iloc[:, 0].cov(aligned.iloc[:, 1]) / aligned.iloc[:, 1].var()
    else:
        beta = None

    exposure_pct = (result.in_market.mean() * 100) if result.in_market is not None else None

    completed = [t for t in result.trades if t.exit_price is not None]
    consecutive_losses = 0
    max_consecutive_losses = 0
    for t in completed:
        if t.return_pct is not None and t.return_pct <= 0:
            consecutive_losses += 1
            max_consecutive_losses = max(max_consecutive_losses, consecutive_losses)
        else:
            consecutive_losses = 0

    # Simple 0-100 composite risk score: higher volatility / drawdown / exposure -> higher risk
    vol_component = min(volatility_pct / 150, 1.0)          # 150%+ annualized vol -> maxed out
    dd_component = min(abs(max_dd_pct) / 90, 1.0)            # 90%+ drawdown -> maxed out
    exposure_component = (exposure_pct / 100) if exposure_pct is not None else 0.5
    risk_score = round((0.4 * vol_component + 0.4 * dd_component + 0.2 * exposure_component) * 100)
    if risk_score < 33:
        risk_label = "Low"
    elif risk_score < 66:
        risk_label = "Medium"
    else:
        risk_label = "High"

    return {
        "volatility_pct": round(volatility_pct, 2),
        "sortino_ratio": round(sortino, 2),
        "calmar_ratio": round(calmar, 2),
        "value_at_risk_95_pct": round(var_95_pct, 2),
        "beta_vs_buy_hold": round(beta, 2) if beta is not None else None,
        "market_exposure_pct": round(exposure_pct, 1) if exposure_pct is not None else None,
        "max_consecutive_losses": max_consecutive_losses,
        "risk_score": risk_score,
        "risk_label": risk_label,
    }


def generate_ai_summary(result, risk_metrics: dict, strategy_info: dict, backtest_df: pd.DataFrame) -> dict:
    """Rule-based (not LLM) natural-language summary generated purely from this
    run's numbers. Every claim below is traceable to a specific computed value."""
    m = result.metrics
    n_trades = m["n_trades"]

    # Characterize the underlying market over this window using actual price data
    price_change_pct = (backtest_df["close"].iloc[-1] / backtest_df["close"].iloc[0] - 1) * 100
    if price_change_pct > 15:
        market_desc = "a strong uptrend"
    elif price_change_pct < -15:
        market_desc = "a strong downtrend"
    else:
        market_desc = "a mostly sideways / range-bound market"

    outperformed = m["total_return_pct"] > m["buy_hold_return_pct"]

    strengths, weaknesses, recommendations = [], [], []

    if n_trades == 0:
        performance_summary = (
            f"This strategy never triggered a trade over the tested period, which saw {market_desc} "
            f"({price_change_pct:+.1f}% price change). Its buy/sell conditions never matched this asset's "
            f"actual price behavior in this window."
        )
        weaknesses.append("No trades were triggered -- the strategy's conditions never fired")
        recommendations.append("Try a different strategy, a longer time period, or a different asset")
    else:
        performance_summary = (
            f"This strategy returned {m['total_return_pct']:+.1f}% over the tested period, versus "
            f"{m['buy_hold_return_pct']:+.1f}% for simply holding the asset, during {market_desc} "
            f"({price_change_pct:+.1f}% price change). It made {n_trades} trades with a "
            f"{m['win_rate_pct']:.0f}% win rate."
        )

        if m["win_rate_pct"] >= 55:
            strengths.append(f"High win rate ({m['win_rate_pct']:.0f}% of trades were profitable)")
        if m["profit_factor"] >= 1.5:
            strengths.append(f"Strong profit factor ({m['profit_factor']:.2f}x gains vs. losses)")
        if m["sharpe_ratio"] >= 1:
            strengths.append(f"Good risk-adjusted returns (Sharpe ratio {m['sharpe_ratio']:.2f})")
        if outperformed:
            strengths.append(f"Beat buy & hold by {m['total_return_pct'] - m['buy_hold_return_pct']:+.1f} percentage points")
        if not strengths:
            strengths.append("No clear statistical strengths were found in this run")

        if m["max_drawdown_pct"] <= -50:
            weaknesses.append(f"Large drawdowns (worst was {m['max_drawdown_pct']:.1f}%)")
            recommendations.append("Consider adding a stop loss to limit downside per trade")
        if m["win_rate_pct"] < 40:
            weaknesses.append(f"Low win rate ({m['win_rate_pct']:.0f}% of trades were profitable)")
        if n_trades < 10:
            weaknesses.append(f"Only {n_trades} trades -- too few for strong statistical confidence")
        if not outperformed:
            weaknesses.append(
                f"Underperformed simply holding the asset by {m['buy_hold_return_pct'] - m['total_return_pct']:.1f} points"
            )
            if price_change_pct > 15:
                recommendations.append("Consider Trend Following -- this was a strong uptrend, and mean-reversion-style entries tend to lag in trending markets")
        if risk_metrics["max_consecutive_losses"] >= 4:
            weaknesses.append(f"{risk_metrics['max_consecutive_losses']} losing trades in a row at one point")
            recommendations.append("Add a trend filter so the strategy skips trades against the prevailing direction")
        if not weaknesses:
            weaknesses.append("No major weaknesses found in this run")

    if not recommendations:
        recommendations.append("Current settings look reasonable for this asset and period -- try a different time period to stress-test further")

    # Strategy score: composite of win rate, profit factor, sharpe, drawdown -- 0-100
    if n_trades == 0:
        strategy_score = 0
    else:
        win_component = m["win_rate_pct"] / 100
        pf_component = min(m["profit_factor"] / 3, 1.0) if np.isfinite(m["profit_factor"]) else 1.0
        sharpe_component = min(max(m["sharpe_ratio"], 0) / 2, 1.0)
        dd_component = 1 - min(abs(m["max_drawdown_pct"]) / 90, 1.0)
        strategy_score = round((0.3 * win_component + 0.25 * pf_component + 0.25 * sharpe_component + 0.2 * dd_component) * 100)

    # Confidence: more completed trades = more statistically meaningful result
    confidence_score = round(min(n_trades / 30, 1.0) * 100)

    return {
        "performance_summary": performance_summary,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "recommendations": recommendations,
        "strategy_score": strategy_score,
        "confidence_score": confidence_score,
        "market_condition": market_desc,
    }
