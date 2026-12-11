"""Build a client's portfolio from fund returns and their PortfolioSpec.

    profile --(spec.profile_to_spec)--> PortfolioSpec --(build_portfolio)--> weights + explanation

make_client_strategy wraps this in the standard strategy shape (past returns in, weights
out), so a client's portfolio can be run through backtest.walk_forward like any benchmark.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from models.estimation import covariance, equilibrium_returns, expected_returns, reference_weights
from models.optimizer import mean_variance
from models.spec import MARKET_RISK_AVERSION, PortfolioSpec, step
from models.universe import load_universe  # noqa: F401  (re-exported for convenience)

# The reference portfolio: a standard balanced mix. A client with the market's risk
# aversion and no binding limits ends up holding exactly this. Crypto gets a token 1%, so its
# expected return reflects a small place in a balanced portfolio, not its recent run.
REFERENCE_MIX = {"equity": 0.60, "bonds": 0.34, "real_assets": 0.05, "crypto": 0.01}

def esg_scores(funds: pd.DataFrame, universe: pd.DataFrame) -> pd.Series:
    """Takes the eligible funds and the full universe; returns each fund's ESG score (1-100).
    Funds without a score (Treasuries, gold, ...) get the median score of the universe, so
    they neither help nor hurt much."""
    all_scores = universe["esg_score"] if "esg_score" in universe.columns else pd.Series(dtype=float)
    fill = all_scores.median() if all_scores.notna().any() else 50.0
    return all_scores.reindex(funds.index).fillna(fill).astype(float)


TOL = 1e-4  # how close to a limit counts as "at the limit" when explaining

# Positions smaller than this are dropped and the portfolio is re-optimized over the rest,
# so clients hold a manageable number of funds. 0 turns it off.
MIN_POSITION = 0.02


@dataclass
class PortfolioSettings:
    """How portfolios are built. The defaults are the project's design; the other values exist
    to test that each choice matters (report/robustness.py).

    expected_returns: "equilibrium" (returns that make the reference portfolio optimal) or
        "historical" (the average return in the window, as in textbook Markowitz).
    shrink: Ledoit-Wolf shrinkage of the covariance (False = plain sample covariance).
    skip_duplicates: leave out funds marked duplicate_of another fund.
    min_position: smallest position kept (0 = keep every position).
    reference_mix: share of each bucket in the reference portfolio.
    """

    expected_returns: str = "equilibrium"
    shrink: bool = True
    skip_duplicates: bool = True
    min_position: float = MIN_POSITION
    reference_mix: dict = field(default_factory=lambda: dict(REFERENCE_MIX))


DEFAULT_SETTINGS = PortfolioSettings()


class InfeasibleSpec(ValueError):
    """Raised when no portfolio can satisfy all of a client's rules at once."""


@dataclass
class PortfolioResult:
    weights: pd.Series  # by ticker, sums to 1, only funds with weight > 0
    expected_returns: pd.Series  # annual, the equilibrium estimates used
    explanation: list[str]  # spec.reasons, then which limits shaped the result
    trace: list = field(default_factory=list)  # spec.trace, then the optimizer's step (see optimizer_step)
    unused: list = field(default_factory=list)  # answers that don't change the mix, and why (spec.unused)


BUCKET_WORDS = (("equity", "stocks"), ("bonds", "bonds"), ("real_assets", "real assets"), ("crypto", "crypto"))


def whole_percents(shares) -> dict:
    """Takes {name: share} (fractions summing to 1); returns {name: whole percent} that add up to exactly 100,
    by the largest-remainder method: every share is rounded down, then the points still missing go to the
    shares with the largest remainders. Plain rounding can give 99% or 101% (29.6% + 70.4% -> 30% + 70% is fine,
    but 33.4% x 3 -> 99%), so every percentage shown for one portfolio comes from here."""
    shares = {k: max(float(v), 0.0) for k, v in dict(shares).items()}
    total = sum(shares.values())
    if total <= 0:
        return {k: 0 for k in shares}
    exact = {k: 100 * v / total for k, v in shares.items()}
    out = {k: int(x) for k, x in exact.items()}
    by_remainder = sorted(exact, key=lambda k: (exact[k] - out[k], exact[k]), reverse=True)
    for k in by_remainder[: 100 - sum(out.values())]:
        out[k] += 1
    return out


def mix_words(mix, sep: str = " · ") -> str:
    """Takes {bucket: share}; returns "85% stocks · 4% bonds · 11% real assets" (buckets held only), in whole
    percents that add up to 100 (whole_percents)."""
    pct = whole_percents({b: mix.get(b, 0) for b, _ in BUCKET_WORDS})
    return sep.join(f"{pct[b]}% {w}" for b, w in BUCKET_WORDS if pct[b] > 0)


def optimizer_step(weights: pd.Series, funds: pd.DataFrame, spec: PortfolioSpec, limits: list[str],
                   n_eligible: int) -> dict:
    """Takes the final weights, the funds held, the spec, explain_limits' sentences and how many funds
    the client could hold; returns the last step of the decision trace: what the optimizer did."""
    mix = weights.groupby(funds["bucket"].reindex(weights.index)).sum()
    return step(
        "optimizer", "The optimizer's choice", mix_words(mix),
        f"Mean-variance optimization over {n_eligible} ETFs picks the {len(weights)}-fund mix with the best expected "
        "return for this risk level, within every limit above. " + " ".join(limits),
        f"maximize μ·w − λ/2 · wᵀΣw (λ = {spec.risk_aversion:.2f}), fully invested, no short sales; μ = equilibrium "
        "returns that make a 60/34/5/1 mix optimal (no chasing recent winners); Σ = Ledoit-Wolf, 2 years of daily "
        "returns")


def eligible_funds(universe: pd.DataFrame, spec: PortfolioSpec, available, skip_duplicates: bool = True) -> pd.DataFrame:
    """Takes the universe, a spec and the tickers that have data; returns the universe rows
    the client may hold (not excluded, and unless skip_duplicates is False, not a duplicate
    of another fund)."""
    if skip_duplicates and "duplicate_of" in universe.columns:
        dup = universe["duplicate_of"].fillna("")
    else:
        dup = pd.Series("", universe.index)
    available = set(available)
    keep = [t for t in universe.index if t in available and t not in spec.excluded_tickers and not dup[t]]
    return universe.loc[keep]


def check_feasible(funds: pd.DataFrame, spec: PortfolioSpec) -> None:
    """Takes the eligible funds and a spec; raises InfeasibleSpec with a plain-English reason
    if no fully-invested, long-only portfolio meets every rule. Simple checks first (they give
    clearer messages), then a linear program that looks for any portfolio at all."""
    n, cap = len(funds), spec.max_weight
    if n == 0:
        raise InfeasibleSpec("No eligible funds left after exclusions.")
    if n * cap < 1 - 1e-9:
        raise InfeasibleSpec(f"Only {n} funds at max {cap:.0%} each cannot reach 100%.")
    for bucket, (lo, _) in spec.bucket_bounds.items():
        room = (funds["bucket"] == bucket).sum() * cap
        if room < lo - 1e-9:
            raise InfeasibleSpec(f"Need at least {lo:.0%} in {bucket}, but its funds can hold only {room:.0%}.")
    if spec.min_esg_score is not None:
        best = funds["esg"].sort_values(ascending=False)
        n_full, rest = int(1 // cap), 1 - int(1 // cap) * cap  # best case: top funds at the cap
        best_avg = cap * best.iloc[:n_full].sum() + rest * (best.iloc[n_full] if len(best) > n_full else 0)
        if best_avg < spec.min_esg_score - 1e-9:
            raise InfeasibleSpec(f"Need an average ESG score of {spec.min_esg_score:.0f}, but the best "
                                 f"possible with these funds is {best_avg:.1f}.")

    a_ub, b_ub = [], []
    for bucket, (lo, hi) in spec.bucket_bounds.items():
        member = (funds["bucket"] == bucket).astype(float).values
        a_ub += [member, -member]
        b_ub += [hi, -lo]
    if spec.min_esg_score is not None:
        a_ub.append(-funds["esg"].values)
        b_ub.append(-spec.min_esg_score)
    lp = linprog(np.zeros(n), A_ub=np.array(a_ub) if a_ub else None, b_ub=b_ub or None,
                 A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[(0, cap)] * n)
    if lp.status != 0:
        raise InfeasibleSpec("The asset-class, ESG and fund-size limits conflict with each other.")


def usable_spec(spec: PortfolioSpec, universe: pd.DataFrame, returns: pd.DataFrame,
                settings: "PortfolioSettings | None" = None) -> PortfolioSpec:
    """Takes a spec, the universe and the daily returns the portfolio will be built from; returns the
    spec, or its fallback (the same spec without the optional personal limits) if those limits can't
    be met with the client's eligible funds. Specs without a fallback come back unchanged."""
    if spec.fallback is None:
        return spec
    settings = settings or DEFAULT_SETTINGS
    funds = eligible_funds(universe, spec, returns.dropna(axis=1, how="any").columns, settings.skip_duplicates)
    try:
        check_feasible(funds.assign(esg=esg_scores(funds, universe)), spec)
        return spec
    except InfeasibleSpec:
        return spec.fallback


def explain_limits(w: pd.Series, funds: pd.DataFrame, spec: PortfolioSpec, cov: pd.DataFrame | None = None,
                   max_variance: float | None = None) -> list[str]:
    """Takes final weights, the eligible funds and the spec (and the covariance and risk budget, if any);
    returns a sentence for each limit the portfolio is pressed against (the limits that shaped it)."""
    notes = []
    w = w.reindex(funds.index, fill_value=0.0)
    if max_variance is not None and cov is not None:
        c = cov.loc[funds.index, funds.index]
        if float(w @ c @ w) >= max_variance * 0.995:
            notes.append(f"Total risk is at its budget: the volatility of a plain {spec.risk_budget:.0%} stock / "
                         f"{1 - spec.risk_budget:.0%} bond mix ({max_variance ** 0.5:.1%}).")
    for bucket, (lo, hi) in spec.bucket_bounds.items():
        share = w[funds.index[funds["bucket"] == bucket]].sum()
        if hi < 1 and share >= hi - TOL:
            notes.append(f"{bucket} is at its {hi:.0%} maximum (at this risk level the optimizer would hold more; the maximum decides).")
        elif lo > 0 and share <= lo + TOL:
            notes.append(f"{bucket} is at its {lo:.0%} minimum.")
    if spec.min_esg_score is not None and float(funds["esg"] @ w) <= spec.min_esg_score + 0.01:
        notes.append(f"Average ESG score is at the client's minimum of {spec.min_esg_score:.0f}.")
    capped = w.index[w >= spec.max_weight - TOL].tolist()
    if capped:
        notes.append(f"{', '.join(capped)} at the {spec.max_weight:.0%} single-fund cap.")
    if not notes:
        notes.append("No limit is binding: the mix reflects the client's risk aversion alone.")
    return notes


def build_portfolio(returns: pd.DataFrame, universe: pd.DataFrame, spec: PortfolioSpec,
                    start_weights: pd.Series | None = None,
                    settings: PortfolioSettings = DEFAULT_SETTINGS) -> PortfolioResult:
    """Takes daily fund returns (past window only), the universe and a client's spec;
    returns the client's portfolio with an explanation. start_weights (e.g. the last
    rebalance's portfolio) only speeds up the solver; settings changes how the portfolio is
    built (see PortfolioSettings; the defaults are the project's design).

    Funds with any missing return in the window (not yet launched) are left out, so funds
    with different start dates can share one universe."""
    spec = usable_spec(spec, universe, returns, settings)  # optional personal limits never block a portfolio
    returns = returns.dropna(axis=1, how="any")
    funds = eligible_funds(universe, spec, returns.columns, settings.skip_duplicates)
    funds = funds.assign(esg=esg_scores(funds, universe))
    check_feasible(funds, spec)

    tickers = funds.index
    hedge = None
    if spec.liability_hedge:
        missing = [t for t in spec.liability_hedge if t not in returns.columns]
        if missing:
            raise InfeasibleSpec(f"No return data for liability proxy {missing}.")
        tickers = tickers.union(pd.Index(spec.liability_hedge), sort=False)
        hedge = pd.Series(spec.liability_hedge)

    cov = covariance(returns[tickers], shrink=settings.shrink)
    if settings.expected_returns == "historical":
        mu = expected_returns(returns[tickers])
    elif settings.expected_returns == "equilibrium":
        mu = equilibrium_returns(cov, reference_weights(funds, settings.reference_mix), MARKET_RISK_AVERSION)
    else:
        raise ValueError(f"Unknown expected_returns setting {settings.expected_returns!r}")

    budget = risk_budget(funds, cov, spec)
    weights = _optimize(funds, mu, cov, hedge, spec, start_weights, budget)
    n_eligible, notes = len(funds), []
    # Drop positions under min_position and re-optimize until none is left. Each round removes at least one fund,
    # so this ends; stopping after a fixed number of rounds could leave a 0.2% position (and a "0%" asset class).
    for _ in range(len(funds)):
        small = weights.index[weights < settings.min_position]
        if len(small) == 0:
            break
        kept = funds.drop(index=small)
        try:
            check_feasible(kept, spec)
        except InfeasibleSpec:
            notes.append(f"Some positions are under {settings.min_position:.0%}: dropping them would break a limit.")
            break
        funds, weights = kept, _optimize(kept, mu, cov, hedge, spec, weights, budget)
    weights = weights[weights > TOL]
    weights /= weights.sum()
    avg_esg = float(funds["esg"].reindex(weights.index) @ weights)
    limits = explain_limits(weights, funds, spec, cov, budget)
    explanation = list(spec.reasons) + limits + notes
    explanation.append(f"Average ESG score of the portfolio: {avg_esg:.1f} out of 100.")
    trace = list(spec.trace) or [step(f"rule-{i}", "Rule", "", r) for i, r in enumerate(spec.reasons)]
    trace.append(optimizer_step(weights, funds, spec, limits + notes, n_eligible))
    return PortfolioResult(weights, mu[weights.index], explanation, trace, list(spec.unused))


def risk_budget(funds: pd.DataFrame, cov: pd.DataFrame, spec: PortfolioSpec) -> float | None:
    """Takes the eligible funds, the covariance and the spec; returns the most variance the portfolio may
    have (spec.risk_budget): the variance of the plain stock/bond reference mix with that share in stocks.
    None if the spec sets no risk budget."""
    if spec.risk_budget is None:
        return None
    share = float(spec.risk_budget)
    ref = reference_weights(funds, {"equity": share, "bonds": 1 - share}).reindex(cov.index).fillna(0.0)
    return float(ref @ cov @ ref)


def _optimize(funds, mu, cov, hedge, spec, x0=None, max_variance=None) -> pd.Series:
    """Mean-variance over the given funds with all the spec's limits; returns weights.
    The liability proxy stays in the covariance even if the client may not hold it, so the
    hedge can still be measured (see _project_hedge). max_variance is the risk budget; if no
    portfolio can meet it with the other limits (rare), it is dropped rather than failing."""
    idx = funds.index
    args = dict(max_weight=spec.max_weight,
                esg_scores=funds["esg"].values if spec.min_esg_score is not None else None,
                min_esg=spec.min_esg_score or 0.0, buckets=funds["bucket"], bucket_bounds=spec.bucket_bounds,
                hedge=_project_hedge(hedge, cov, idx), x0=x0)
    try:
        w = mean_variance(mu[idx], cov.loc[idx, idx], spec.risk_aversion, max_variance=max_variance, **args)
    except ValueError:
        if max_variance is None:
            raise
        w = mean_variance(mu[idx], cov.loc[idx, idx], spec.risk_aversion, **args)
    return w[w > TOL]


def _project_hedge(hedge, cov, investable):
    """If the liability proxy is investable, the hedge is just that weight. If not, replace it
    with the investable mix that tracks it best (regression on the covariance), so a client
    who excludes TLT still gets a sensible liability hedge."""
    if hedge is None:
        return None
    outside = [t for t in hedge.index if t not in investable]
    if not outside:
        return hedge
    inside = hedge.reindex(investable).fillna(0.0)
    s_ii = cov.loc[investable, investable].values
    for t in outside:
        beta = np.linalg.solve(s_ii, cov.loc[investable, t].values)
        inside += hedge[t] * pd.Series(beta, index=investable)
    return inside


def make_client_strategy(universe: pd.DataFrame, spec: PortfolioSpec,
                         settings: PortfolioSettings = DEFAULT_SETTINGS):
    """Takes the universe, a spec and optional settings; returns strategy(window) -> weights
    for walk_forward. Each rebalance starts the solver from the previous rebalance's weights
    (faster)."""
    last = {"weights": None}

    def strategy(window: pd.DataFrame) -> pd.Series:
        try:
            last["weights"] = build_portfolio(window, universe, spec, last["weights"], settings).weights
            return last["weights"]
        except InfeasibleSpec as e:
            raise InfeasibleSpec(f"Rebalance after {window.index[-1].date()}: {e} Funds with full history "
                                 f"in this window: {window.shape[1]}. Try a later backtest start.") from e

    return strategy
