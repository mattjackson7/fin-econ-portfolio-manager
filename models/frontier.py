"""The efficient frontier within a client's own limits, and where portfolios sit on it.

Each point on the frontier is the best portfolio (highest expected return for its risk) for one
level of risk aversion, found with the same optimizer, expected returns and limits as the
client's real portfolio (asset-class caps, single-fund cap, ESG minimum, exclusions). Expected
returns are the equilibrium excess returns plus the cash rate, so they are total annual returns
(nominal), and the cash rate is where the capital market line starts.

    est = estimates(returns, universe, spec)
    frontier = efficient_frontier(est, spec)
    risk_return(weights, est)       # expected return, volatility and Sharpe of any portfolio
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.estimation import covariance, equilibrium_returns, reference_weights
from models.optimizer import mean_variance
from models.portfolio import DEFAULT_SETTINGS, eligible_funds, esg_scores
from models.spec import MARKET_RISK_AVERSION, PortfolioSpec

RISK_AVERSIONS = np.geomspace(0.3, 60, 24)  # the range swept to trace the frontier


@dataclass
class Estimates:
    funds: pd.DataFrame  # eligible funds (universe rows) with an "esg" column
    excess_returns: pd.Series  # equilibrium expected returns above cash, annual
    cov: pd.DataFrame  # annual covariance
    risk_free: float  # cash rate, annual


def estimates(returns: pd.DataFrame, universe: pd.DataFrame, spec: PortfolioSpec, risk_free: float = 0.0,
              settings=DEFAULT_SETTINGS) -> Estimates:
    """Takes daily returns (past window), the universe, a client's spec and the cash rate;
    returns the inputs the optimizer uses for that client: eligible funds, equilibrium excess
    returns and the covariance (the same as in portfolio.build_portfolio)."""
    returns = returns.dropna(axis=1, how="any")
    funds = eligible_funds(universe, spec, returns.columns, settings.skip_duplicates)
    funds = funds.assign(esg=esg_scores(funds, universe))
    cov = covariance(returns[funds.index], shrink=settings.shrink)
    mu = equilibrium_returns(cov, reference_weights(funds, settings.reference_mix), MARKET_RISK_AVERSION)
    return Estimates(funds, mu, cov, risk_free)


def risk_return(weights: pd.Series, est: Estimates) -> dict:
    """Takes weights and Estimates; returns the portfolio's expected (total) return, volatility
    and Sharpe ratio. Funds outside the estimates count as zero."""
    w = weights.reindex(est.excess_returns.index).fillna(0.0)
    excess = float(w @ est.excess_returns)
    vol = float(np.sqrt(w @ est.cov @ w))
    return {"expected_return": est.risk_free + excess, "volatility": vol,
            "sharpe": excess / vol if vol > 0 else None}


def efficient_frontier(est: Estimates, spec: PortfolioSpec, risk_aversions=RISK_AVERSIONS) -> pd.DataFrame:
    """Takes Estimates and the client's spec; returns the frontier as a table of volatility and
    expected (total) return, lowest risk first. Each row is the optimizer's portfolio for one
    risk aversion, under the client's limits."""
    f = est.funds
    points = []
    x0 = None
    for lam in sorted(risk_aversions, reverse=True):  # from cautious to bold, warm-starting each
        w = mean_variance(
            est.excess_returns, est.cov, lam, max_weight=spec.max_weight,
            esg_scores=f["esg"].values if spec.min_esg_score is not None else None,
            min_esg=spec.min_esg_score or 0.0, buckets=f["bucket"], bucket_bounds=spec.bucket_bounds, x0=x0,
        )
        x0 = w
        rr = risk_return(w, est)
        points.append((rr["volatility"], rr["expected_return"]))
    df = pd.DataFrame(points, columns=["volatility", "expected_return"]).sort_values("volatility")
    # keep only points that add return for the extra risk (removes solver noise at the ends)
    df = df[df["expected_return"].cummax() == df["expected_return"]]
    return df.drop_duplicates().reset_index(drop=True)
