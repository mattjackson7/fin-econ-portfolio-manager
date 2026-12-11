"""How funds and portfolios respond to U.S. macro changes: the link to the Fed project.

For each fund we regress its quarterly return on the quarterly changes in four macro
variables (the same FRED series the Fed project uses):

    fund return = a + b1 * Δpolicy rate + b2 * Δ10-year yield + b3 * Δinflation + b4 * Δunemployment

Each b is the fund's sensitivity: its return (as a fraction) for a 1-percentage-point change in
that variable, holding the others fixed. For example b2 = -0.16 on a long Treasury fund means
it loses about 16% when the 10-year yield rises 1 point, which is its duration.

This describes the past well for long Treasury funds (the 10-year sensitivity matches their duration,
R² up to 0.98), but fund by fund it is noisy: the policy rate and the 10-year yield move together, so the
regression can't tell their effects apart, and a coefficient that misses |t| >= 2 drops to zero. Near-
identical funds then disagree (MUB +0.2% vs VTEB -3.7% for the same shock), short funds can lose more than
longer ones, and high-yield funds show no rate effect at all. It fails for stocks too: long yields tend to
rise when the economy is strong, which is also when stocks rise, so the regression says stocks gain when
yields rise. That is correlation, not the effect of a Fed hike. So scenarios use three channels
(scenario_betas):

  1. Interest rates -> bond funds: duration. A bond fund's price changes by -duration x the change in the
     yield at its maturity (taken at its duration). A surprise policy-rate change moves short yields most
     and long ones less: Kuttner (2001) estimates 0.79 at 3 months, 0.72 at 1 year, 0.61 at 2 years, 0.48
     at 5, 0.32 at 10 (the Fed project's pass-through) and 0.19 at 30 years per surprise point, interpolated
     in between (1 at an overnight maturity). A 10-year yield change beyond that pass-through (a term-premium
     move, e.g. a custom shock or QE) moves a maturity m by min(m / 10, 1) of it. Durations are the funds'
     published figures (data/bond_durations.csv); a bond fund without one uses its category's median, and
     failing that the regression above. So identical funds move together and longer funds move more.
  2. Interest-rate surprise -> stocks and real assets: Bernanke and Kuttner (2005) find a
     surprise 0.25-point cut raises U.S. stocks about 1%, i.e. -4% per surprise 1-point hike,
     scaled by each fund's beta to the U.S. stock market.
  3. Inflation and unemployment -> every fund: the regression, only where the estimate is
     statistically reliable (|t| >= 2); otherwise no effect.

A Fed scenario (changes from the Fed project's model) becomes factor changes via fed_scenario(),
which uses the Fed project's own estimate of how the policy rate and QE move the 10-year yield.

    sens = estimate_sensitivities(prices, load_macro())
    betas = scenario_betas(sens, universe, market_betas(prices))
    scenario_impact(betas, weights, fed_scenario(policy_rate=+2.0))
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MACRO_FILE = Path(__file__).resolve().parents[1] / "data" / "macro.csv"
DURATIONS_FILE = Path(__file__).resolve().parents[1] / "data" / "bond_durations.csv"
FACTORS = ["policy_rate", "yield_10y", "inflation", "unemployment"]
FACTOR_LABELS = {
    "policy_rate": "policy rate",
    "yield_10y": "10-year Treasury yield",
    "inflation": "core PCE inflation",
    "unemployment": "unemployment rate",
}
MIN_QUARTERS = 20  # a fund needs at least 5 years of quarterly returns to be estimated
MIN_T = 2.0  # only use regression sensitivities at least this many standard errors from zero

# Bernanke and Kuttner (2005): a surprise 1-point rise in the policy rate lowers U.S. stocks ~4%.
STOCK_RESPONSE_PER_POINT = -0.04
MARKET_FUND = "SPY"  # stands for the U.S. stock market when measuring market betas
RATE_CHANNEL_BUCKETS = ("bonds",)  # funds whose rate effects come from the regression

# From the Fed project (hand-off document, section 3.3): a 1-point policy rate change moves
# the 10-year yield 0.32 points, and QE worth 1% of GDP lowers it 0.034 points.
RATE_PASS_THROUGH_10Y = 0.32
QE_EFFECT_10Y = 0.034

# How a surprise 1-point policy-rate change moves Treasury yields at each maturity (years): Kuttner (2001),
# "Monetary policy surprises and interest rates", Journal of Monetary Economics, Table 1 (surprise component,
# 1989-2000). Its 10-year 0.32 is the Fed project's pass-through above. Overnight = the policy rate itself.
YIELD_CURVE_RESPONSE = ((0.0, 1.0), (0.25, 0.79), (1.0, 0.72), (2.0, 0.61), (5.0, 0.48),
                        (10.0, RATE_PASS_THROUGH_10Y), (30.0, 0.19))
TERM_PREMIUM_FULL_AT = 10.0  # a 10-year yield move beyond the pass-through reaches maturity m by min(m / 10, 1)


def load_durations(path=DURATIONS_FILE) -> pd.Series:
    """Reads data/bond_durations.csv; returns each bond fund's duration in years (empty if the file is missing)."""
    if not Path(path).exists():
        return pd.Series(dtype=float)
    d = pd.read_csv(path, index_col="ticker")["duration_years"]
    return d.astype(float)


def curve_response(maturity: float) -> float:
    """Takes a maturity in years; returns how many points its yield moves per surprise 1-point policy-rate change
    (YIELD_CURVE_RESPONSE, interpolated; flat beyond 30 years)."""
    m, r = zip(*YIELD_CURVE_RESPONSE)
    return float(np.interp(max(maturity, 0.0), m, r))


def duration_betas(duration: float) -> tuple[float, float]:
    """Takes a bond fund's duration (years); returns its (policy_rate, yield_10y) sensitivities: return per
    1-point change, as in scenario_betas. Price change = -duration x yield change at its maturity, where the yield
    change = curve_response x policy change + min(m / 10, 1) x (10-year change - its pass-through)."""
    d = max(float(duration), 0.0)
    term = min(d / TERM_PREMIUM_FULL_AT, 1.0)
    per_10y = -d * term / 100
    per_policy = -d * (curve_response(d) - RATE_PASS_THROUGH_10Y * term) / 100
    return per_policy, per_10y


def load_macro(path=MACRO_FILE) -> pd.DataFrame:
    """Reads data/macro.csv (made by data/load_macro.py); returns quarter-end levels, in %."""
    return pd.read_csv(path, index_col=0, parse_dates=True)


def quarterly_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Takes daily prices; returns each fund's return over each calendar quarter (quarter-end
    to quarter-end). A fund's first, partial quarter is left out."""
    q = prices.resample("QE").last()
    first = prices.apply(lambda s: s.first_valid_index())
    r = q.pct_change(fill_method=None)
    for t, d in first.items():  # the quarter the fund launched in is not a full quarter
        if pd.notna(d):
            r.loc[r.index <= d + pd.offsets.QuarterEnd(0), t] = np.nan
    return r.iloc[1:]


@dataclass
class Sensitivities:
    betas: pd.DataFrame  # fund x factor: return per 1-point change
    t_stats: pd.DataFrame  # fund x factor: how reliably each beta differs from zero (|t| > 2 ≈ reliable)
    stats: pd.DataFrame  # per fund: r_squared, quarters, first quarter used


def estimate_sensitivities(prices: pd.DataFrame, macro: pd.DataFrame, start=None, end=None) -> Sensitivities:
    """Takes daily fund prices and quarterly macro levels (optionally a period); returns each
    fund's sensitivities from an ordinary least-squares regression of its quarterly return on
    the quarterly changes in FACTORS. Funds with fewer than MIN_QUARTERS quarters are skipped."""
    changes = macro[FACTORS].diff().loc[start:end]
    returns = quarterly_returns(prices).reindex(changes.index)
    betas, tstats, stats = {}, {}, {}
    for fund in returns.columns:
        data = pd.concat([returns[fund], changes], axis=1).dropna()
        n = len(data)
        if n < MIN_QUARTERS:
            continue
        y = data[fund].values
        x = np.column_stack([np.ones(n), data[FACTORS].values])
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ coef
        sigma2 = resid @ resid / (n - x.shape[1])
        se = np.sqrt(np.diag(sigma2 * np.linalg.inv(x.T @ x)))
        betas[fund] = coef[1:]
        tstats[fund] = coef[1:] / se[1:]
        stats[fund] = {"r_squared": 1 - resid @ resid / ((y - y.mean()) @ (y - y.mean())),
                       "quarters": n, "first_quarter": data.index.min().date()}
    return Sensitivities(
        pd.DataFrame(betas, index=FACTORS).T,
        pd.DataFrame(tstats, index=FACTORS).T,
        pd.DataFrame(stats).T,
    )


def fed_scenario(policy_rate: float = 0.0, inflation: float = 0.0, unemployment: float = 0.0,
                 qe_pct_gdp: float = 0.0, yield_10y: float | None = None) -> pd.Series:
    """Takes changes from a Fed-project scenario, in percentage points (QE in % of GDP bought,
    negative for runoff); returns the change in each factor. Unless given directly, the 10-year
    yield change uses the Fed project's estimates: 0.32 × policy rate change − 0.034 × QE."""
    if yield_10y is None:
        yield_10y = RATE_PASS_THROUGH_10Y * policy_rate - QE_EFFECT_10Y * qe_pct_gdp
    return pd.Series({"policy_rate": policy_rate, "yield_10y": yield_10y,
                      "inflation": inflation, "unemployment": unemployment})[FACTORS]


def market_betas(prices: pd.DataFrame, market: str = MARKET_FUND, years: int = 5) -> pd.Series:
    """Takes daily prices; returns each fund's beta to the U.S. stock market (how much it moves
    per 1% market move) over the last `years` years of daily returns."""
    r = prices.ffill(limit=5).pct_change(fill_method=None)
    r = r.loc[r.index.max() - pd.DateOffset(years=years):]
    m = r[market]
    return r.apply(lambda f: f.cov(m) / m.loc[f.dropna().index].var() if f.notna().sum() > 60 else np.nan)


def bond_durations(universe: pd.DataFrame, durations: pd.Series) -> pd.Series:
    """Takes the universe and published durations; returns a duration for every bond fund that has one or whose
    category has one (the category's median stands in), so look-alike funds share a rate sensitivity."""
    bonds = universe.index[universe["bucket"].isin(RATE_CHANNEL_BUCKETS)]
    known = durations.reindex(bonds).dropna()
    out = known.copy()
    if "category" in universe.columns and len(known):
        median = known.groupby(universe.loc[known.index, "category"]).median()
        for t in bonds.difference(known.index):
            cat = universe.loc[t, "category"]
            if cat in median.index:
                out[t] = median[cat]
    return out


def scenario_betas(sens: Sensitivities, universe: pd.DataFrame, mkt_betas: pd.Series,
                   durations: pd.Series | None = None) -> pd.DataFrame:
    """Takes the regression results, the universe (for each fund's bucket and category), market betas and
    optionally bond durations (default data/bond_durations.csv); returns the sensitivities used for scenarios
    (fund x factor), built from the three channels described at the top of this file. Unreliable regression
    estimates (|t| < MIN_T) are set to zero."""
    reliable = sens.betas.where(sens.t_stats.abs() >= MIN_T, 0.0)
    dur = bond_durations(universe, load_durations() if durations is None else durations)
    funds = universe.index.intersection(sens.betas.index.union(mkt_betas.dropna().index).union(dur.index))
    out = pd.DataFrame(0.0, index=funds, columns=FACTORS)
    for t in funds:
        if t in reliable.index:
            out.loc[t, ["inflation", "unemployment"]] = reliable.loc[t, ["inflation", "unemployment"]]
        if universe.loc[t, "bucket"] in RATE_CHANNEL_BUCKETS:
            if t in dur.index:
                out.loc[t, ["policy_rate", "yield_10y"]] = duration_betas(dur[t])
            elif t in reliable.index:
                out.loc[t, ["policy_rate", "yield_10y"]] = reliable.loc[t, ["policy_rate", "yield_10y"]]
        elif pd.notna(mkt_betas.get(t)):
            out.loc[t, "policy_rate"] = mkt_betas[t] * STOCK_RESPONSE_PER_POINT
    return out


def portfolio_sensitivity(betas: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Takes fund sensitivities (from scenario_betas) and portfolio weights; returns the
    portfolio's sensitivity to each factor. Funds without an estimate count as zero."""
    return betas.reindex(weights.index).fillna(0.0).T @ weights


def scenario_impact(betas: pd.DataFrame, weights: pd.Series, shock: pd.Series) -> dict:
    """Takes fund sensitivities (from scenario_betas), portfolio weights and a shock (from
    fed_scenario); returns the estimated return of each fund and of the portfolio, the
    contribution of each factor, and a plain-English explanation. This is the immediate effect
    of the change, not a forecast of returns."""
    fund_returns = betas.reindex(weights.index).fillna(0.0) @ shock
    by_factor = portfolio_sensitivity(betas, weights) * shock
    total = float(by_factor.sum())
    missing = [t for t in weights.index if t not in betas.index]
    lines = [f"Estimated immediate effect on the portfolio: {total:+.1%}."]
    for f in by_factor.abs().sort_values(ascending=False).index:
        if shock[f] != 0 and abs(by_factor[f]) >= 0.0005:
            lines.append(f"{FACTOR_LABELS[f]} {shock[f]:+.2f} points: {by_factor[f]:+.1%}")
    if missing:
        lines.append(f"No estimate (too little history) for {', '.join(missing)}; counted as no effect.")
    return {"portfolio": total, "funds": fund_returns, "by_factor": by_factor, "explanation": lines}


# From the Fed project's hand-off (section 2.4): 2026 Q3 actual fed funds rate and its rule's rate.
ACTUAL_RATE, FED_PROJECT_RULE_RATE = 3.67, 5.61


def rule_scenario(inflation: float = 0.0, unemployment: float = 0.0) -> pd.Series:
    """Takes surprises in inflation and unemployment (points); returns the shock if the Fed follows
    the Fed project's public rule: the rate responds by policy_rule.data_to_rate (+1.90 per point of
    inflation, -2.33 per point of unemployment) and the 10-year yield by the pass-through."""
    from models.policy_rule import data_to_rate
    return fed_scenario(policy_rate=data_to_rate(inflation, unemployment), inflation=inflation,
                        unemployment=unemployment)


def standard_scenarios() -> dict:
    """Returns the Fed scenarios shown in the report and the dashboard: {name: shock}. The last
    three assume the Fed follows the Fed project's public rule, so the data decide the rate."""
    return {
        f"Fed adopts the Fed project's rule today ({ACTUAL_RATE}% -> {FED_PROJECT_RULE_RATE}%)":
            fed_scenario(policy_rate=FED_PROJECT_RULE_RATE - ACTUAL_RATE),
        "Surprise 1-point rate hike": fed_scenario(policy_rate=1.0),
        "Surprise 1-point rate cut": fed_scenario(policy_rate=-1.0),
        "QE: Fed buys bonds worth 10% of GDP (rates at zero)": fed_scenario(qe_pct_gdp=10.0),
        "Inflation 2 points higher than expected (no Fed response)": fed_scenario(inflation=2.0),
        "Public rule: inflation 1 point above expectations (rule raises rates 1.90)": rule_scenario(inflation=1.0),
        "Public rule: unemployment 1 point above expectations (rule cuts rates 2.33)": rule_scenario(unemployment=1.0),
        "Public rule: stagflation, inflation +3 and unemployment +2 (rule raises rates 1.04)":
            rule_scenario(inflation=3.0, unemployment=2.0),
    }
