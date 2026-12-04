"""Value at risk (VaR) and expected shortfall (ES) of a portfolio.

(models/risk.py is something else: the client's risk *tolerance*.)

Definitions, for a confidence level c (e.g. 95%) and a horizon of h trading days. Losses are
positive numbers: a VaR of 0.021 means "lose 2.1% or more".
    VaR   the loss that is exceeded only (1 - c) of the time: minus the (1 - c) quantile of the
          portfolio's h-day return.
    ES    the average loss in those worst (1 - c) of cases: minus the mean of the h-day returns at
          or below that quantile. ES is the same measure as CVaR (conditional VaR); the dashboard
          calls it "Expected shortfall (CVaR)". ES is always at least as large as VaR.

Two methods, shown side by side because they answer slightly different questions:
    historical()  historical simulation: today's weights applied to each fund's actual daily returns
                  over the last LOOKBACK_DAYS trading days (or since every held fund has existed, if
                  shorter; at least MIN_DAYS). The weights are held constant (rebalanced daily). An
                  h-day return is the compounded return over every overlapping run of h days.
                  No assumption about the shape of returns, so fat tails and crashes count.
    parametric()  normal (variance-covariance) method from the model's own expected returns and
                  covariance, the same ones the optimizer uses:
                      mu_h = h * (w'mu) / 252,  sigma_h = sqrt(h * w'Sigma w / 252),  z = Phi^-1(c)
                      VaR = z * sigma_h - mu_h
                      ES  = sigma_h * phi(z) / (1 - c) - mu_h
                  Smooth and stable, but it understates losses when returns have fat tails.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm

TRADING_DAYS = 252
LOOKBACK_DAYS = 5 * TRADING_DAYS  # historical window: the last five years
MIN_DAYS = 2 * TRADING_DAYS  # fewer shared days than this and the result is flagged as short
HORIZONS = {"1 day": 1, "1 month": 21}
CONFIDENCES = (0.95, 0.99)


@dataclass(frozen=True)
class Tail:
    var: float  # loss, as a positive fraction of the portfolio
    es: float  # average loss beyond the VaR, as a positive fraction


@dataclass(frozen=True)
class HistoricalResult(Tail):
    returns: pd.Series  # the portfolio's h-day returns the figures come from
    start: date
    end: date
    days: int  # daily observations used
    short_history: bool  # fewer than MIN_DAYS shared days


def _tail(returns: np.ndarray, confidence: float) -> Tail:
    q = float(np.quantile(returns, 1 - confidence))  # linear interpolation between order statistics
    worst = returns[returns <= q]
    return Tail(var=-q, es=-float(worst.mean()))


def portfolio_returns(weights: pd.Series, daily_returns: pd.DataFrame, lookback: int = LOOKBACK_DAYS) -> pd.Series:
    """Takes weights (by ticker) and daily fund returns; returns the portfolio's daily return with
    those weights held constant, over the last `lookback` days on which every held fund has a return."""
    w = weights[weights > 0]
    missing = [t for t in w.index if t not in daily_returns.columns]
    if missing:
        raise ValueError(f"No returns for {missing}")
    r = daily_returns[w.index].dropna(how="any").iloc[-lookback:]
    return (r @ (w / w.sum())).rename("portfolio")


def horizon_returns(daily: pd.Series, horizon_days: int) -> pd.Series:
    """Takes daily returns; returns compounded returns over every overlapping run of horizon_days."""
    if horizon_days == 1:
        return daily
    log = np.log1p(daily).rolling(horizon_days).sum().dropna()
    return np.expm1(log)


def historical(weights: pd.Series, daily_returns: pd.DataFrame, confidence: float = 0.95,
               horizon_days: int = 1, lookback: int = LOOKBACK_DAYS) -> HistoricalResult:
    """Historical-simulation VaR and ES (see the module docstring)."""
    daily = portfolio_returns(weights, daily_returns, lookback)
    if len(daily) < horizon_days + 20:
        raise ValueError("Too little shared history to measure these funds' risk.")
    h = horizon_returns(daily, horizon_days)
    t = _tail(h.values, confidence)
    return HistoricalResult(var=t.var, es=t.es, returns=h, start=daily.index[0].date(), end=daily.index[-1].date(),
                            days=len(daily), short_history=len(daily) < MIN_DAYS)


def parametric(weights: pd.Series, expected_returns: pd.Series, cov: pd.DataFrame, confidence: float = 0.95,
               horizon_days: int = 1) -> Tail:
    """Normal (variance-covariance) VaR and ES from annual expected (total) returns and an annual
    covariance (see the module docstring). Funds outside them count as zero."""
    w = weights.reindex(cov.index).fillna(0.0)
    mu_h = float(w @ expected_returns.reindex(cov.index).fillna(0.0)) * horizon_days / TRADING_DAYS
    sigma_h = float(np.sqrt(w @ cov @ w * horizon_days / TRADING_DAYS))
    z = float(norm.ppf(confidence))
    return Tail(var=z * sigma_h - mu_h, es=sigma_h * float(norm.pdf(z)) / (1 - confidence) - mu_h)
