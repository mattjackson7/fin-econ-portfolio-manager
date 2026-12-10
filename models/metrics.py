"""Performance statistics for a series of daily portfolio returns.

Sharpe ratios are measured against the T-bill return actually earned each day (tbill_returns: the SHV
T-bill ETF), not a single rate for the whole period and never zero, so they compare like with like across
2007-2026, when T-bills paid anything from 0% to 5%."""
import numpy as np
import pandas as pd

TRADING_DAYS = 252
TBILL_FUNDS = ("SHV", "BIL", "SGOV")  # 0-1 year T-bill ETFs, first choice first


def tbill_returns(returns: pd.DataFrame) -> pd.Series:
    """Takes daily fund returns; returns the daily T-bill return over the same dates: SHV's, filled from
    BIL then SGOV where it is missing. The first days before any of them traded (Jan 2007, six days) count
    as zero."""
    out = pd.Series(np.nan, index=returns.index)
    for t in TBILL_FUNDS:
        if t in returns.columns:
            out = out.fillna(returns[t])
    return out.fillna(0.0)


def performance_summary(returns: pd.Series, rf: "float | pd.Series" = 0.0, periods: int = TRADING_DAYS) -> pd.Series:
    """Annual return, annual volatility, Sharpe ratio, max drawdown, and 95% CVaR (daily).
    rf is the risk-free rate: daily T-bill returns (a Series, see tbill_returns; the accurate choice for a
    past period) or one annual rate. Sharpe ratio = average daily return above it, annualized, divided by
    the annualized volatility of that excess return."""
    wealth = (1 + returns).cumprod()
    ann_return = wealth.iloc[-1] ** (periods / len(returns)) - 1
    ann_vol = returns.std() * np.sqrt(periods)
    daily_rf = rf.reindex(returns.index).fillna(0.0) if isinstance(rf, pd.Series) else rf / periods
    excess = returns - daily_rf
    sharpe = excess.mean() * periods / (excess.std() * np.sqrt(periods))
    max_drawdown = (wealth / wealth.cummax() - 1).min()
    var_95 = returns.quantile(0.05)
    cvar_95 = returns[returns <= var_95].mean()
    return pd.Series(
        {
            "Annual return": ann_return,
            "Annual volatility": ann_vol,
            "Sharpe ratio": sharpe,
            "Max drawdown": max_drawdown,
            "CVaR 95% (daily)": cvar_95,
        }
    )
