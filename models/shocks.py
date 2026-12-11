"""Shock scenarios: the immediate effect of a market or economic shock on a portfolio.

Nothing here changes the client's portfolio: every function takes weights and returns what
would happen to them. Two kinds of scenario:

1. Factor shocks (any combination). A shock is a dict of moves:
       policy_rate, yield_10y, inflation, unemployment   change in percentage points
       equity, oil, dollar, bitcoin                       return as a fraction (-0.30 = falls 30%)
       credit_spread                                      change in the high-yield spread, points
   Two channels turn them into fund returns, and the fund returns add up:
   - Macro (models/macro.py, the link to the Fed project): quarterly sensitivities to the policy
     rate, 10-year yield, inflation and unemployment. The 10-year yield follows the policy rate by
     the Fed project's pass-through unless given.
   - Markets: each fund's weekly return over the last YEARS years regressed on five market
     factors at once: U.S. stocks (SPY), oil (WTI), the U.S. dollar (broad index), credit (HYG
     minus IEF: high-yield bonds' return over Treasuries) and bitcoin. As in macro.py only
     sensitivities at least 2 standard errors from zero are used. A spread change becomes a credit
     return through the high-yield market's spread duration, estimated from the same data.
   With co-movement on (the default), market factors you don't set move as they typically have
   alongside the ones you do set (their historical regression on them), e.g. a 30% stock fall
   comes with the dollar's usual rise and wider credit spreads. Off, they are held fixed.
   Effects are linear in the shock: a first-order estimate of the immediate move, not a forecast.

2. Historical replays: each fund's actual return over a past crisis (models/evaluate.CRISES).
   Funds that didn't exist yet stand in with a fund of the same category (or asset class) that
   did; bitcoin uses its own price where there is one. The stand-ins are listed in the result.

    betas = market_betas(prices, load_factors())
    result = factor_shock(weights, {"oil": 0.5}, macro_betas, betas)
    result = replay(weights, "2008 financial crisis", prices, universe, factors)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from models.evaluate import CRISES
from models.fx import load_factors, weekly
from models.macro import FACTOR_LABELS, FACTORS as MACRO_FACTORS, fed_scenario, scenario_impact

YEARS = 5
MIN_WEEKS = 52
MIN_T = 2.0
MARKET_FACTORS = ("equity", "oil", "dollar", "credit", "bitcoin")
SHOCK_KEYS = ("policy_rate", "yield_10y", "inflation", "unemployment", "equity", "oil", "dollar",
              "credit_spread", "bitcoin")
DEFAULT_SPREAD_DURATION = 3.5  # used if too few weeks of spread data to estimate it
LABELS = {
    **FACTOR_LABELS,
    "equity": "U.S. stocks", "oil": "oil price", "dollar": "U.S. dollar", "credit": "credit spreads",
    "credit_spread": "high-yield credit spread", "bitcoin": "bitcoin",
}
POINTS = ("policy_rate", "yield_10y", "inflation", "unemployment", "credit_spread")  # shocks in points


# ---- Presets ----
@dataclass(frozen=True)
class Preset:
    key: str
    label: str
    description: str
    shock: dict = field(default_factory=dict)
    crisis: str | None = None  # a historical replay instead of a factor shock


# The Fed project's public rule: policy-rate change per point of inflation and of unemployment.
try:
    from models.policy_rule import data_to_rate as _data_to_rate
    _RULE_INFLATION, _RULE_UNEMPLOYMENT = _data_to_rate(1.0), -_data_to_rate(0.0, 1.0)
except (FileNotFoundError, KeyError):  # the Fed project's files aren't there: use its published values
    _RULE_INFLATION, _RULE_UNEMPLOYMENT = 1.9016, 2.3302

PRESETS = {p.key: p for p in [
    Preset("rates_up_1", "Rates +1 pt", "The Fed raises its policy rate by 1 point by surprise.", {"policy_rate": 1.0}),
    Preset("rates_up_3", "Rates +3 pts", "The Fed raises its policy rate by 3 points by surprise.", {"policy_rate": 3.0}),
    Preset("rate_cut_1", "Rate cut −1 pt", "The Fed cuts its policy rate by 1 point by surprise.", {"policy_rate": -1.0}),
    Preset("inflation_2", "Inflation +2 pts", "Inflation comes in 2 points higher than expected.", {"inflation": 2.0}),
    Preset("rule_inflation_1", "Rule: inflation +1 pt", "Inflation comes in 1 point above expectations and the Fed "
           "follows the Fed project's public rule, raising rates 1.90 points (1 + 0.90 per point).",
           {"inflation": 1.0, "policy_rate": _RULE_INFLATION}),
    Preset("rule_unemployment_1", "Rule: unemployment +1 pt", "Unemployment comes in 1 point above expectations and "
           "the Fed follows the public rule, cutting rates 2.33 points.",
           {"unemployment": 1.0, "policy_rate": -_RULE_UNEMPLOYMENT}),
    Preset("rule_stagflation", "Rule: stagflation", "Inflation +3 points and unemployment +2 points, with the Fed "
           "following the public rule: the two pull in opposite directions, so rates rise only "
           f"{3 * _RULE_INFLATION - 2 * _RULE_UNEMPLOYMENT:.2f} points.",
           {"inflation": 3.0, "unemployment": 2.0, "policy_rate": 3 * _RULE_INFLATION - 2 * _RULE_UNEMPLOYMENT}),
    Preset("oil_up_50", "Oil +50%", "The oil price jumps 50%, with the moves that usually come with it.", {"oil": 0.5}),
    Preset("oil_down_40", "Oil −40%", "The oil price falls 40%, with the moves that usually come with it.", {"oil": -0.4}),
    Preset("equity_crash_30", "Stocks −30%", "U.S. stocks fall 30%, with the moves that usually come with it.",
           {"equity": -0.3}),
    Preset("stagflation", "Stagflation", "A stress test with stated assumptions: oil +40%, inflation +3 points, "
           "unemployment +2 points, the Fed raising rates 2 points to fight inflation, and U.S. stocks −20%.",
           {"oil": 0.4, "inflation": 3.0, "unemployment": 2.0, "policy_rate": 2.0, "equity": -0.2}),
    Preset("strong_dollar_10", "Dollar +10%", "The U.S. dollar rises 10% against other currencies.", {"dollar": 0.10}),
    Preset("credit_crunch", "Credit crunch", "High-yield credit spreads widen by 3 points.", {"credit_spread": 3.0}),
    Preset("crypto_crash_60", "Bitcoin −60%", "Bitcoin falls 60%.", {"bitcoin": -0.6}),
    Preset("replay_2008", "2008 crisis", "Each fund's actual return from the October 2007 peak to the March 2009 low.",
           crisis="2008 financial crisis"),
    Preset("replay_2020", "2020 COVID crash", "Each fund's actual return from February 19 to March 23, 2020.",
           crisis="2020 COVID crash"),
    Preset("replay_2022", "2022 rate shock", "Each fund's actual return through 2022's inflation and rate rises "
           "(January 3 to October 12).", crisis="2022 inflation and rate rises"),
]}


def clean_shock(shock: dict | None) -> dict:
    """Takes a shock with any of SHOCK_KEYS (others ignored); returns it with numbers only, zeros dropped."""
    out = {}
    for k in SHOCK_KEYS:
        v = (shock or {}).get(k)
        if v is not None and np.isfinite(float(v)) and float(v) != 0:
            out[k] = float(v)
    return out


def describe_shock(shock: dict) -> str:
    """A shock in words, e.g. "oil price +50%, U.S. stocks −30%"."""
    parts = []
    for k, v in clean_shock(shock).items():
        amount = f"{v:+.2f} pts" if k in POINTS else f"{v:+.0%}"
        parts.append(f"{LABELS.get(k, k)} {amount.replace('-', '−')}")
    return ", ".join(parts) or "no change"


# ---- Market sensitivities ----
@dataclass
class MarketBetas:
    betas: pd.DataFrame  # fund x MARKET_FACTORS: return per unit factor return (insignificant -> 0)
    t_stats: pd.DataFrame
    factor_cov: pd.DataFrame  # weekly covariance of the factors, for co-movement
    spread_duration: float  # credit return per 1.00 (100 points) rise in the high-yield spread, positive
    weeks: int
    as_of: object


def factor_returns(prices: pd.DataFrame, factors: pd.DataFrame, years: int = YEARS) -> pd.DataFrame:
    """Weekly returns of the five market factors over the last `years` years."""
    w = pd.DataFrame({
        "equity": weekly(prices["SPY"]),
        "oil": weekly(factors["oil"].dropna()),
        "dollar": weekly(factors["dollar"].dropna()),
        "credit": weekly(prices["HYG"]) - weekly(prices["IEF"]),
        "bitcoin": weekly(factors["bitcoin"].dropna()),
    }).dropna()
    w = w.replace([np.inf, -np.inf], np.nan).dropna()
    return w.loc[w.index.max() - pd.DateOffset(years=years):]


def _spread_duration(prices: pd.DataFrame, factors: pd.DataFrame) -> float:
    spread = factors["hy_spread"].dropna().resample("W-FRI").last().diff() / 100
    credit = (weekly(prices["HYG"]) - weekly(prices["IEF"])).reindex(spread.index)
    data = pd.concat([credit.rename("c"), spread.rename("s")], axis=1).dropna()
    if len(data) < MIN_WEEKS:
        return DEFAULT_SPREAD_DURATION
    slope = float(np.cov(data["c"], data["s"])[0, 1] / data["s"].var())
    return -slope if slope < 0 else DEFAULT_SPREAD_DURATION


def market_betas(prices: pd.DataFrame, factors: pd.DataFrame | None = None, years: int = YEARS) -> MarketBetas:
    """Takes daily fund prices (including SPY, HYG and IEF) and data/factors.csv; returns every fund's
    sensitivity to the five market factors (joint least squares on weekly returns)."""
    factors = load_factors() if factors is None else factors
    f = factor_returns(prices, factors, years)
    funds = weekly(prices).reindex(f.index)
    betas, tstats = {}, {}
    for t in funds.columns:
        data = pd.concat([funds[t].rename("y"), f], axis=1).dropna()
        n = len(data)
        if n < MIN_WEEKS:
            continue
        X = np.column_stack([np.ones(n), data[list(MARKET_FACTORS)].values])
        y = data["y"].values
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        se = np.sqrt(np.diag((resid @ resid) / (n - X.shape[1]) * np.linalg.pinv(X.T @ X)))
        betas[t], tstats[t] = coef[1:], coef[1:] / np.where(se[1:] > 0, se[1:], np.nan)
    b = pd.DataFrame(betas, index=list(MARKET_FACTORS)).T
    ts = pd.DataFrame(tstats, index=list(MARKET_FACTORS)).T
    return MarketBetas(b.where(ts.abs() >= MIN_T, 0.0), ts, f.cov(), _spread_duration(prices, factors),
                       len(f), f.index.max().date())


def market_moves(shock: dict, mb: MarketBetas, co_move: bool = True) -> tuple[pd.Series, list]:
    """Takes a shock and the market sensitivities; returns the move of each market factor (as a
    return) and the names of the factors that moved only through co-movement."""
    shock = clean_shock(shock)
    given = {}
    for k in ("equity", "oil", "dollar", "bitcoin"):
        if k in shock:
            given[k] = shock[k]
    if "credit_spread" in shock:  # wider spreads = high-yield bonds lose against Treasuries
        given["credit"] = -mb.spread_duration * shock["credit_spread"] / 100
    moves = pd.Series(0.0, index=list(MARKET_FACTORS))
    for k, v in given.items():
        moves[k] = v
    implied = []
    if co_move and given:
        s = list(given)
        u = [k for k in MARKET_FACTORS if k not in given]
        cov = mb.factor_cov
        coef = cov.loc[u, s].values @ np.linalg.pinv(cov.loc[s, s].values)
        for k, v in zip(u, coef @ np.array([given[k] for k in s])):
            moves[k] = float(v)
            if abs(v) >= 0.0005:
                implied.append(k)
    return moves, implied


# ---- Results ----
@dataclass
class ScenarioResult:
    name: str
    description: str
    impact: float  # immediate return of the portfolio
    by_fund: pd.DataFrame  # weight, fund_return, contribution (by ticker)
    by_factor: pd.Series  # contribution of each factor to the portfolio's return (factor shocks)
    moves: dict  # every factor's move, including co-movements (factor shocks)
    explanation: list
    kind: str  # "factor" or "historical"
    proxies: dict = field(default_factory=dict)  # replays: fund -> stand-in used


def factor_shock(weights: pd.Series, shock: dict, macro_betas: pd.DataFrame, mb: MarketBetas,
                 co_move: bool = True, name: str = "Custom shock", description: str | None = None) -> ScenarioResult:
    """Takes weights, a shock (see the module docstring), the macro scenario sensitivities
    (macro.scenario_betas), the market sensitivities (market_betas) and whether unset market factors
    co-move; returns the immediate effect on every fund and the portfolio."""
    shock = clean_shock(shock)
    w = weights[weights > 0]
    macro_shock = fed_scenario(policy_rate=shock.get("policy_rate", 0.0), inflation=shock.get("inflation", 0.0),
                               unemployment=shock.get("unemployment", 0.0), yield_10y=shock.get("yield_10y"))
    macro = scenario_impact(macro_betas, w, macro_shock)
    moves, implied = market_moves(shock, mb, co_move)
    b = mb.betas.reindex(w.index).fillna(0.0)
    market_fund = b @ moves
    fund_return = (macro["funds"].reindex(w.index).fillna(0.0) + market_fund).clip(lower=-1.0)
    contribution = w * fund_return
    by_factor = pd.concat([macro["by_factor"], (b.mul(w, axis=0).sum() * moves)])
    by_factor = by_factor[by_factor.abs() > 0]
    impact = float(contribution.sum())

    all_moves = {**{k: float(macro_shock[k]) for k in MACRO_FACTORS if macro_shock[k] != 0},
                 **{k: float(v) for k, v in moves.items() if abs(v) >= 0.0005}}
    lines = [f"Estimated immediate effect on the portfolio: {impact:+.1%}.".replace("-", "−")]
    for f in by_factor.abs().sort_values(ascending=False).index:
        if abs(by_factor[f]) >= 0.0005:
            move = all_moves.get(f, 0.0)
            amount = f"{move:+.2f} pts" if f in MACRO_FACTORS else f"{move:+.1%}"
            factor = LABELS[f][0].upper() + LABELS[f][1:]
            effect = f"{by_factor[f]:+.1%}".replace("-", "−")
            lines.append(f"{factor} {amount.replace('-', '−')}{' (typical co-move)' if f in implied else ''}: "
                         f"{effect} for the portfolio")
    for k in ("inflation", "unemployment"):
        if k in shock and abs(by_factor.get(k, 0.0)) < 0.0005:
            lines.append(f"In the data, {LABELS[k]} surprises have no reliable link (|t| < 2) to these funds' returns, "
                         f"so they add nothing here.")
    if "policy_rate" in shock and "yield_10y" not in shock and macro_shock["yield_10y"] != 0:
        lines.append(f"The 10-year yield follows the policy rate by the Fed project's estimate "
                     f"({macro_shock['yield_10y']:+.2f} points).")
    bonds = [t for t in w.index if t in macro_betas.index and macro_betas.loc[t, "yield_10y"] != 0]  # only bonds have one
    if ("policy_rate" in shock or "yield_10y" in shock) and bonds:
        lines.append("Bond funds move by −duration × the change in the yield at their maturity: a surprise rate rise "
                     "lifts short yields most (Kuttner 2001), but longer funds still lose more because their duration "
                     "is longer. Look-alike funds (e.g. two municipal-bond funds) therefore move together.")
    if implied:
        lines.append("Market factors not set moved as they typically have alongside the ones set "
                     "(weekly data, last five years); other factors held fixed.")
    no_market = [t for t in w.index if t not in mb.betas.index]
    if no_market and any(k in shock for k in ("equity", "oil", "dollar", "bitcoin", "credit_spread")):
        lines.append(f"Too little history for market sensitivities: {', '.join(no_market)} (counted as no effect).")
    lines.append("A linear, first-order estimate of the immediate move, not a forecast.")
    return ScenarioResult(name, description or describe_shock(shock), impact,
                          pd.DataFrame({"weight": w, "fund_return": fund_return, "contribution": contribution}),
                          by_factor, all_moves, lines, "factor")


def _stand_in(ticker: str, universe: pd.DataFrame, available: set) -> str | None:
    """A fund of the same category (else asset class) that has prices for the whole crisis."""
    row = universe.loc[ticker]
    for col in ("category", "bucket"):
        peers = [t for t in universe.index[universe[col] == row[col]] if t in available and t != ticker]
        if peers:
            ref = universe.loc[peers, "ref_weight"] if "ref_weight" in universe.columns else pd.Series(1.0, peers)
            return str(ref.fillna(0).idxmax())
    return None


def replay(weights: pd.Series, crisis: str, prices: pd.DataFrame, universe: pd.DataFrame,
           factors: pd.DataFrame | None = None, crises=CRISES) -> ScenarioResult:
    """Takes weights, a crisis name (models/evaluate.CRISES), daily prices, the universe and the factor
    data (for bitcoin); returns each fund's actual return over the crisis and the portfolio's."""
    start, end = (pd.Timestamp(d) for d in crises[crisis])
    w = weights[weights > 0]
    window = prices.loc[start:end]
    first, last = window.iloc[0], window.ffill().iloc[-1]
    available = set(first.index[first.notna() & last.notna()])  # priced for the whole crisis
    returns, proxies = {}, {}
    btc = None
    if factors is not None and "bitcoin" in factors:
        b = factors["bitcoin"].loc[start:end].dropna()
        if len(b) > 1 and b.index[0] - start <= pd.Timedelta(days=7):
            btc = float(b.iloc[-1] / b.iloc[0] - 1)
    for t in w.index:
        is_crypto = t in universe.index and universe.loc[t, "bucket"] == "crypto"
        if t in available:
            returns[t] = float(last[t] / first[t] - 1)
        elif is_crypto and btc is not None:
            returns[t], proxies[t] = btc, "bitcoin's own price"
        else:  # nothing else behaves like bitcoin, so crypto gets no stand-in fund
            sub = None if is_crypto or t not in universe.index else _stand_in(t, universe, available)
            returns[t] = float(last[sub] / first[sub] - 1) if sub else 0.0
            proxies[t] = sub or "no comparable fund (counted as no change)"
    fund_return = pd.Series(returns)
    contribution = w * fund_return
    impact = float(contribution.sum())
    lines = [f"Replaying {crisis} ({start.date()} to {end.date()}) on today's weights: {impact:+.1%}."]
    worst = contribution.sort_values().head(3)
    lines.append("Largest drags: " + ", ".join(f"{t} {fund_return[t]:+.0%}" for t in worst.index if worst[t] < 0) + "."
                 if (worst < 0).any() else "No holding lost money over this period.")
    if proxies:
        lines.append("Not yet trading then, so a stand-in was used: " +
                     "; ".join(f"{t} → {p}" for t, p in proxies.items()) + ".")
    lines.append("Actual past returns over the period, with today's weights held throughout; not a forecast.")
    return ScenarioResult(crisis, f"Actual returns, {start.date()} to {end.date()}", impact,
                          pd.DataFrame({"weight": w, "fund_return": fund_return, "contribution": contribution}),
                          pd.Series(dtype=float), {}, lines, "historical", proxies)


def run(weights: pd.Series, preset: str | None, shock: dict | None, *, macro_betas, mb: MarketBetas,
        prices: pd.DataFrame, universe: pd.DataFrame, factors: pd.DataFrame | None = None,
        co_move: bool = True) -> ScenarioResult:
    """Runs a preset (by key) or a custom shock on the weights."""
    if preset:
        if preset not in PRESETS:
            raise ValueError(f"Unknown scenario {preset!r}. Presets: {list(PRESETS)}")
        p = PRESETS[preset]
        if p.crisis:
            return replay(weights, p.crisis, prices, universe, factors)
        return factor_shock(weights, p.shock, macro_betas, mb, co_move, name=p.label, description=p.description)
    return factor_shock(weights, shock or {}, macro_betas, mb, co_move)
