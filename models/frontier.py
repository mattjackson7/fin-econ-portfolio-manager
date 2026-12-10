"""The efficient frontier within a client's own limits, and where portfolios sit on it.

Each point on the frontier is the best portfolio (highest expected return for its risk) for one
level of risk aversion, found with the same optimizer, expected returns and limits as the
client's real portfolio (asset-class caps, single-fund cap, ESG minimum, exclusions). Expected
returns are the equilibrium excess returns plus the cash rate, so they are total annual returns
(nominal), and the cash rate is where the capital market line starts.

    est = estimates(returns, universe, spec)
    frontier = efficient_frontier(risky(est), spec)   # the frontier of risky assets (no T-bill funds)
    risk_return(weights, est)       # expected return, volatility and Sharpe of any portfolio
    min_variance_point(est, spec)   # the least risky portfolio within the limits
    fund_points(est)                # each eligible fund on its own
    tangency(frontier, rf)          # the frontier portfolio with the best Sharpe ratio for a given rf
    complete_portfolio(point, tan, rf, lam)  # y*: the share in the tangency portfolio, the rest in T-bills

As in the textbook (two-fund separation): the efficient frontier is drawn from the risky assets only, and
T-bill funds (category cash_like) are the risk-free asset. The capital market line runs from the risk-free
rate through the tangency portfolio, the risky frontier's best Sharpe ratio, and lies above the frontier
everywhere else. A client whose optimal share y* = (E[r_T] - r_f) / (lambda sigma_T^2) is below 1 holds the
tangency portfolio plus T-bills: a point on the CML, with the tangency's Sharpe ratio. Above 1 they would have
to borrow; clients can't, so the optimizer moves up the risky frontier instead, at a lower Sharpe ratio.
With equilibrium (CAPM) expected returns every diversified portfolio earns close to the market's reward for
risk, so the risky frontier runs close to the CML and those Sharpe ratios differ only a little.

The expected returns are fixed (equilibrium excess returns plus the market cash rate). The
risk-free rate given to tangency() is the risk-free asset the capital market line starts from,
so changing it moves the tangency portfolio along the frontier but never changes any weights.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from models.estimation import covariance, equilibrium_returns, reference_weights
from models.optimizer import mean_variance
from models.portfolio import DEFAULT_SETTINGS, eligible_funds, esg_scores
from models.spec import MARKET_RISK_AVERSION, PortfolioSpec

RISK_AVERSIONS = np.geomspace(0.2, 120, 60)  # the range swept to trace the frontier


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


RISK_FREE_CATEGORY = "cash_like"  # T-bill funds: the risk-free asset, not part of the risky frontier


def risky(est: Estimates) -> Estimates:
    """Takes Estimates; returns them without the T-bill funds (the risk-free asset), for the frontier of
    risky assets."""
    cash = est.funds.index[est.funds["category"] == RISK_FREE_CATEGORY]
    if len(cash) == len(est.funds):
        return est
    return Estimates(est.funds.drop(index=cash), est.excess_returns.drop(cash), est.cov.drop(index=cash, columns=cash),
                     est.risk_free)


def complete_portfolio(point: dict, tan: dict, risk_free: float, risk_aversion: float) -> dict:
    """Takes a portfolio's {volatility, expected_return}, the tangency portfolio, the risk-free rate and the
    client's risk aversion; returns where the portfolio sits against the capital market line:
    y_star = (E[r_T] - r_f) / (lambda sigma_T^2), the textbook optimal share in the tangency portfolio;
    on_cml: the portfolio's Sharpe ratio is the tangency's (within 0.005), so it has the same risk and return
    as y = sigma / sigma_T in the tangency portfolio and 1 - y in T-bills; beyond: it is riskier than the
    tangency portfolio (staying on the CML there would need borrowing)."""
    premium, vol_t = tan["expected_return"] - risk_free, tan["volatility"]
    sharpe_t = premium / vol_t
    sharpe = (point["expected_return"] - risk_free) / point["volatility"]
    return {"y_star": premium / (risk_aversion * vol_t ** 2), "y": point["volatility"] / vol_t,
            "on_cml": abs(sharpe - sharpe_t) <= 0.005, "beyond": point["volatility"] > vol_t * 1.02,
            "sharpe": sharpe, "tangency_sharpe": sharpe_t}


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


def _limited(mu: pd.Series, est: Estimates, spec: PortfolioSpec, risk_aversion: float, x0=None) -> pd.Series:
    """The optimizer under all of the client's limits, for any expected returns."""
    f = est.funds
    return mean_variance(mu, est.cov, risk_aversion, max_weight=spec.max_weight,
                         esg_scores=f["esg"].values if spec.min_esg_score is not None else None,
                         min_esg=spec.min_esg_score or 0.0, buckets=f["bucket"],
                         bucket_bounds=spec.bucket_bounds, x0=x0)


def min_variance_point(est: Estimates, spec: PortfolioSpec) -> dict:
    """Takes Estimates and the spec; returns the lowest-volatility portfolio within the client's
    limits: its expected return, volatility, Sharpe ratio and weights."""
    w = _limited(est.excess_returns * 0.0, est, spec, 1.0)
    return {**risk_return(w, est), "weights": w[w > 1e-4]}


def fund_points(est: Estimates) -> pd.DataFrame:
    """Takes Estimates; returns each eligible fund's own volatility and expected (total) return."""
    vol = pd.Series(np.sqrt(np.diag(est.cov.values)), index=est.cov.index)
    return pd.DataFrame({"volatility": vol, "expected_return": est.risk_free + est.excess_returns}).loc[est.funds.index]


def tangency(frontier: pd.DataFrame, risk_free: float, samples: int = 400) -> dict | None:
    """Takes the frontier (volatility, expected_return) and a risk-free rate; returns the point on
    it with the highest Sharpe ratio, (return - risk_free) / volatility: where the capital market
    line touches the frontier. None if no point earns more than the risk-free rate."""
    f = frontier.sort_values("volatility")
    if len(f) < 2:
        return None
    # Between the computed frontier points, and the points themselves (exact portfolios, so the best of them
    # is never missed by the straight-line interpolation in between).
    vol = np.concatenate([np.linspace(f["volatility"].iloc[0], f["volatility"].iloc[-1], samples), f["volatility"]])
    ret = np.concatenate([np.interp(vol[:samples], f["volatility"], f["expected_return"]), f["expected_return"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = np.where(vol > 0, (ret - risk_free) / vol, -np.inf)
    i = int(np.argmax(sharpe))
    if not np.isfinite(sharpe[i]) or sharpe[i] <= 0:
        return None
    return {"volatility": float(vol[i]), "expected_return": float(ret[i]), "sharpe": float(sharpe[i])}
