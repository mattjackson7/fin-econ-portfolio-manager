"""Turn a client profile into a PortfolioSpec: the fixed set of numbers the optimizer needs.

Every rule is a short function of a few named constants (the POLICY section below), so each
number in a client's spec can be explained in one sentence, and spec.reasons records those
sentences for the report and the dashboard.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from models import goals as g
from models import personal
from models.clients import IndividualProfile, InstitutionalProfile

# ---- POLICY: the team's judgment calls. Change them here, nowhere else. ----

# Risk aversion of "the market". A client with this risk aversion holds the reference
# portfolio (see estimation.equilibrium_returns), and it sets the reward for risk in the equilibrium
# returns: the reference mix (60/34/5/1, about 10.9% volatility) is expected to earn
# MARKET_RISK_AVERSION x its volatility = a Sharpe ratio of about 0.41, close to a balanced portfolio's
# long-run historical Sharpe (~0.4). The textbook 2.5 is calibrated to an all-stock market; applied to a
# balanced mix it implies a Sharpe of only 0.27, which understated every portfolio's expected reward.
# Changing it doesn't change any mix: client risk aversions are scaled by the same factor.
MARKET_RISK_AVERSION = 3.75
# Survey tolerance (1-10) that corresponds to the market's risk aversion.
MIDPOINT_TOLERANCE = 5.5
# Every this many points of tolerance halves (or doubles) risk aversion.
TOLERANCE_POINTS_PER_HALVING = 2.0

# Horizon sets the most the client may hold in equity: a straight line from
# EQUITY_CAP_SHORT at horizon 0 to EQUITY_CAP_LONG at LONG_HORIZON years or more. A client can
# set their own limit instead (IndividualProfile.equity_limit, 0 to 100%), whatever the horizon.
EQUITY_CAP_SHORT = 0.20
EQUITY_CAP_LONG = 1.00
LONG_HORIZON = 30
REAL_ASSETS_CAP = 0.15  # gold + real estate, for everyone without a policy range
# Crypto (the bitcoin ETF) is volatile and has a short history, so it is kept to a small share.
# Clients who don't want it exclude the "crypto" category.
CRYPTO_CAP = 0.10

# Risk capacity: funded ratio (resources / cost of essential goals) mapped linearly to a
# 1-10 tolerance between these points. The client's tolerance used is the lower of what
# they said (willingness) and this (capacity).
CAPACITY_FUNDED_LOW, CAPACITY_AT_LOW = 0.5, 3.0
CAPACITY_FUNDED_HIGH, CAPACITY_AT_HIGH = 1.2, 10.0

# Endowments keep this many years of spending in bonds so they never sell stocks in a crash
# to make payouts.
ENDOWMENT_LIQUIDITY_YEARS = 3


@dataclass
class PortfolioSpec:
    """Everything the optimizer needs to know about a client.

    risk_aversion: lambda in "maximize expected return - lambda/2 * variance".
    bucket_bounds: {asset class: (min share, max share)} using universe.csv's bucket column.
    max_weight: cap on any single fund.
    min_esg_score: minimum portfolio-average ESG score (1-100), or None for no ESG rule.
    excluded_tickers: funds the client will not hold.
    liability_hedge: {ticker: weight} of a portfolio that behaves like the client's
        liabilities. If set, the optimizer minimizes the risk of assets *minus* liabilities
        (surplus risk) instead of the risk of assets alone. Used for pensions.
    reasons: one plain-English sentence per rule applied.
    trace: the same decisions as an ordered chain of steps, for the "Why this portfolio" view and the
        assistant: dicts {key, step, value, detail, formula} (see step()). key is stable across clients,
        so two traces can be compared step by step.
    unused: answers that were recorded but don't change the mix, each with why (so it's clear they
        were considered, not ignored).
    stats: numbers worth showing (horizon, funded ratio, required return).
    risk_budget: if set, total risk may be no more than that of a plain stock/bond mix with this share in
        stocks (the stock limit). Without it a client with a short horizon and a big appetite for risk would
        get round the stock limit by loading up on the riskiest bonds, real assets and crypto instead.
    fallback: the same spec without the optional personal limits (models/personal.py), used if those
        limits can't all be met with the client's funds, so optional details never stop a portfolio
        from being built. None when no personal limit was applied.
    """

    risk_aversion: float
    bucket_bounds: dict[str, tuple[float, float]]
    max_weight: float = 0.25
    min_esg_score: float | None = None
    excluded_tickers: frozenset[str] = frozenset()
    liability_hedge: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    stats: dict[str, float | None] = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    unused: list[str] = field(default_factory=list)
    risk_budget: float | None = None
    fallback: "PortfolioSpec | None" = field(default=None, repr=False, compare=False)


def _budget_words(eq_cap: float) -> str:
    """The risk budget (PortfolioSpec.risk_budget) in words, for the horizon step."""
    if eq_cap >= 1 - 1e-9:
        return "Total risk is also capped at the broad stock market's, so no fund mix can be riskier than the index."
    return (f"Total risk is also capped at a plain {eq_cap:.0%}/{1 - eq_cap:.0%} stock/bond mix's, so the limit can't be "
            "dodged with other risky assets.")


def tolerance_to_risk_aversion(tolerance: float) -> float:
    """Takes a 1-10 tolerance; returns a risk aversion. The midpoint client gets the market's
    risk aversion, and every TOLERANCE_POINTS_PER_HALVING points halves or doubles it
    (tolerance 1 is about 12, 10 is about 0.5)."""
    steps = (MIDPOINT_TOLERANCE - tolerance) / TOLERANCE_POINTS_PER_HALVING
    return MARKET_RISK_AVERSION * 2.0 ** steps


def equity_cap(horizon_years: float, short: float = EQUITY_CAP_SHORT, long: float = EQUITY_CAP_LONG) -> float:
    """Takes a horizon in years (and optionally the caps at horizon 0 and at LONG_HORIZON);
    returns the maximum equity share: a straight line between the two, flat beyond."""
    share = min(max(horizon_years, 0.0), LONG_HORIZON) / LONG_HORIZON
    return short + share * (long - short)


def capacity_tolerance(funded: float) -> float:
    """Takes a funded ratio; returns the 1-10 tolerance the client can afford."""
    return float(np.interp(funded, [CAPACITY_FUNDED_LOW, CAPACITY_FUNDED_HIGH],
                           [CAPACITY_AT_LOW, CAPACITY_AT_HIGH]))


def _default_buckets(eq_cap: float) -> dict[str, tuple[float, float]]:
    """Takes an equity cap; returns bucket bounds with bonds taking whatever is left."""
    return {"equity": (0.0, eq_cap), "bonds": (0.0, 1.0), "real_assets": (0.0, REAL_ASSETS_CAP),
            "crypto": (0.0, CRYPTO_CAP)}


def step(key: str, title: str, value: str, detail: str, formula: str | None = None) -> dict:
    """Takes one decision's stable key, title, result in a few words, a sentence on why, and optionally
    the formula; returns it as a trace step (a plain dict, so it can be saved and sent to the chat)."""
    return {"key": key, "step": title, "value": value, "detail": detail, "formula": formula}


# How each kind of risk answer is described in the explanation (models/risk.py has the formulas).
EVIDENCE_LABELS = {
    "max_loss": "bad-year loss",
    "max_loss_dollars": "bad-year loss in dollars",
    "target_return": "hoped-for return",
    "target_volatility": "comfortable ups and downs",
    "stock_share": "share in stocks",
    "certainty_equivalent": "the 50/50 bet",
    "self_rating": "self-rating",
}


def _money(x: float) -> str:
    return f"${x:,.0f}"


RELAXED_NOTE = ("Your personal details asked for tighter asset-class limits than can be combined with your other "
                "rules (ESG, exclusions, fund caps), so the standard limits are used instead.")


def _personal_limits(p: IndividualProfile, buckets: dict) -> tuple[list[str], list[str]]:
    """Takes an individual's profile and their bucket bounds; applies the optional personal details
    (models/personal.py) to the bounds in place. Returns (a sentence for each limit changed, other
    notes such as the contribution check). With none of the details given, nothing changes and both
    lists are empty."""
    reasons = []
    held = personal.outside_exposure(p.outside_assets)
    for bucket, name in (("real_assets", "real assets (gold and property)"), ("crypto", "crypto")):
        lo, hi = buckets[bucket]
        new = personal.scaled_cap(hi, p.wealth, held.get(bucket, 0.0))
        if new < hi:
            buckets[bucket] = (lo, new)
            reasons.append(f"Up to {new:.0%} in {name}, down from {hi:.0%}: you already hold some outside this account.")
    lo, hi = buckets["equity"]
    new = max(personal.scaled_cap(hi, p.wealth, held.get("equity", 0.0)), hi - personal.MAX_EQUITY_CAP_CUT)
    if new < hi:
        buckets["equity"] = (lo, new)
        reasons.append(f"Equity limited to {new:.0%} (from {hi:.0%}): stocks or a business you hold elsewhere "
                       "already tie part of your wealth to the stock market.")
    floor = personal.short_term_floor(p.short_term_withdrawals, p.short_term_amount, p.wealth)
    if floor > 0:
        buckets["bonds"] = (max(buckets["bonds"][0], floor), buckets["bonds"][1])
        reasons.append(f"At least {floor:.0%} in bonds: money you expect to take out over the next "
                       f"{personal.SHORT_TERM_YEARS} years, so withdrawals never force selling stocks in a crash.")
    notes = []
    if not p.reinvest_dividends:
        notes.append("Dividends and interest are paid out to you, not reinvested. This doesn't change the mix; "
                       "projections assume that income leaves the account.")
    check = personal.contribution_check(p.account_type, p.age, p.annual_savings, p.annual_income, p.contribution_room)
    if check:
        notes.append(f"Account: {check['account']}. {check['message']}")
    return reasons, notes


def individual_spec(p: IndividualProfile) -> PortfolioSpec:
    """Takes an IndividualProfile; returns its PortfolioSpec."""
    reasons, trace = [], []
    savings_years = max((p.savings_until_age or p.age) - p.age, 0)

    if p.goals:
        hz = g.horizon(p.goals, p.age)
        reasons.append(f"Horizon {hz:.1f} years: the value-weighted average time until the goals are paid.")
    elif p.horizon_years is not None:
        hz = float(p.horizon_years)
        reasons.append(f"Horizon {hz:.0f} years: no goals given, so the money is assumed to be for retirement.")
    else:
        raise ValueError(f"{p.name}: give either goals or horizon_years.")

    # Willingness: what the client said about risk.
    if p.risk_evidence:
        parts = "; ".join(f"{EVIDENCE_LABELS.get(k, k)} → {v:.1f}" for k, v in p.risk_evidence.items())
        detail = f"From your answers: {parts}. Averaged."
    else:
        detail = "No risk answers given, so the market's average is assumed. Tell the assistant to change it."
    trace.append(step("willingness", "Willingness to take risk", f"{p.risk_tolerance:.1f} of 10", detail,
                      "each answer → λ (models/risk.py); combined = geometric mean of the λs"))

    # Risk capacity: what the client's resources can afford to lose. Outside assets (optional) add to
    # the resources; dependents and the client's own read of their capacity (optional) can lower it.
    credit = personal.capacity_credit(p.outside_assets)
    resources = max(p.wealth + credit, 0.0) if credit else p.wealth
    funded = g.funded_ratio(resources, p.annual_savings, savings_years, p.goals, p.age)
    if credit > 0:
        debts = "; your other debts are subtracted" if "debts" in p.outside_assets else ""
        reasons.append(f"What you own outside this account adds ${credit:,.0f} to what could make up a loss (part of "
                       f"its value, since it isn't set aside for these goals{debts}).")
    elif credit < 0:
        reasons.append(f"Debts outside this account take ${-credit:,.0f} from what could make up a loss.")
    capacity = capacity_tolerance(funded)
    if p.goals:
        must = [goal.name for goal in p.goals if goal.essential]
        cost = g.present_value(p.goals, p.age, essential_only=True)
        future = g.savings_value(p.annual_savings, savings_years)
        outside = f" + {_money(credit)} credited for assets outside" if credit > 0 else (
            f" − {_money(-credit)} for other debts" if credit < 0 else "")
        trace.append(step(
            "funded", "Can your money cover your must-have goals?", f"{funded:.0%} funded",
            f"{_money(p.wealth)} invested + {_money(future)} of future savings (today's value){outside}, against "
            f"{_money(cost)} needed today for the must-have goals: {', '.join(must) or 'none'}.",
            "funded = (assets + PV of savings) ÷ PV of must-have goals, at a 3% real rate"))
    trace.append(step(
        "capacity", "Capacity to take risk", f"{capacity:.1f} of 10",
        f"The less of your goals your money covers, the less loss it can absorb: {CAPACITY_FUNDED_LOW:.0%} funded → "
        f"{CAPACITY_AT_LOW:.0f}, {CAPACITY_FUNDED_HIGH:.0%}+ → {CAPACITY_AT_HIGH:.0f}.",
        f"capacity = {CAPACITY_AT_LOW:.0f} + {CAPACITY_AT_HIGH - CAPACITY_AT_LOW:.0f} × (funded − "
        f"{CAPACITY_FUNDED_LOW}) ÷ {CAPACITY_FUNDED_HIGH - CAPACITY_FUNDED_LOW:.1f}, kept within "
        f"{CAPACITY_AT_LOW:.0f}–{CAPACITY_AT_HIGH:.0f}"))
    limits = [(capacity, f"resources cover {funded:.0%} of essential goals, so a large loss could not be made up")]
    if p.dependents:
        lowered = personal.dependent_capacity(capacity, p.dependents)
        who = f"{p.dependents} dependent{'s' if p.dependents > 1 else ''}"
        rely = "rely" if p.dependents > 1 else "relies"
        limits = [(lowered, f"resources cover {funded:.0%} of essential goals and {who} {rely} on you, so a large "
                            f"loss would be harder to make up")]
        reasons.append(f"{who} {'lower' if p.dependents > 1 else 'lowers'} the risk you can afford from "
                       f"{capacity:.1f} to {lowered:.1f} of 10.")
        counted = min(p.dependents, personal.MAX_DEPENDENTS_COUNTED)
        trace.append(step(
            "dependents", "People who depend on you", f"{capacity:.1f} → {lowered:.1f}",
            f"Each person relying on you lowers capacity by {personal.DEPENDENT_CAPACITY_STEP} (up to "
            f"{personal.MAX_DEPENDENTS_COUNTED}). Money you pay them from this account also counts as a must-have goal.",
            f"capacity − {personal.DEPENDENT_CAPACITY_STEP} × {counted} = {lowered:.2f}"))
    stated = personal.stated_capacity_cap(p.risk_capacity)
    if stated is not None:
        limits.append((stated, f"you rated your capacity for loss as {p.risk_capacity}"))
        trace.append(step("stated_capacity", "Your own read of your capacity for loss",
                          f"{p.risk_capacity}: at most {stated:.1f}",
                          f"You said a large loss would hurt {p.risk_capacity}ly enough that risk is capped here."))
    capacity, why = min(limits, key=lambda x: x[0])
    tolerance = min(p.risk_tolerance, capacity)
    if capacity < p.risk_tolerance:
        reasons.append(f"Risk tolerance lowered from {p.risk_tolerance:.1f} to {tolerance:.1f}: {why}.")
        binding = "capacity decides"
    else:
        reasons.append(f"Risk tolerance {p.risk_tolerance:.1f} as stated; essential goals are {funded:.0%} funded.")
        binding = "willingness decides"
    lam = tolerance_to_risk_aversion(tolerance)
    trace.append(step(
        "risk_used", "Risk level used", f"{tolerance:.1f} of 10 → λ = {lam:.2f}",
        f"The lower of willingness and capacity; here {binding}. It sets the optimizer's risk aversion λ: "
        "higher λ, fewer stocks.",
        f"λ = {MARKET_RISK_AVERSION} × 2^(({MIDPOINT_TOLERANCE} − {tolerance:.2f}) ÷ {TOLERANCE_POINTS_PER_HALVING:.0f})"
        f" = {lam:.2f}"))

    req = g.required_return(p.wealth, p.annual_savings, savings_years, p.goals, p.age) if p.goals else None
    if p.goals and req is None:
        reasons.append("Warning: the goals cannot be met at any reasonable return. Revise goals or savings.")

    eq_cap = equity_cap(hz)
    if p.equity_limit is not None:
        reasons.append(f"Equity limited to {p.equity_limit:.0%} by the client's choice (the {hz:.0f}-year horizon "
                       f"alone would allow {eq_cap:.0%}). This is the most allowed; risk tolerance decides how much "
                       f"is actually held.")
        trace.append(step("horizon", "Time horizon and the stock limit",
                          f"{hz:.0f} years; stocks ≤ {p.equity_limit:.0%} (your limit)",
                          f"Your own limit replaces the {eq_cap:.0%} the horizon would allow. It's a ceiling, not a "
                          "target: the risk level decides how much is actually held. " + _budget_words(p.equity_limit)))
        eq_cap = float(p.equity_limit)
    else:
        reasons.append(f"Equity capped at {eq_cap:.0%} because of the {hz:.0f}-year horizon.")
        trace.append(step(
            "horizon", "Time horizon and the stock limit", f"{hz:.0f} years → stocks ≤ {eq_cap:.0%}",
            ("Average time until your goals are paid." if p.goals else
             "No goals given, so the money is assumed to be for retirement.")
            + " Money needed soon can't wait out a crash, so the stock limit "
            f"rises from {EQUITY_CAP_SHORT:.0%} (now) to {EQUITY_CAP_LONG:.0%} ({LONG_HORIZON}+ years). A ceiling, not "
            "a target. " + _budget_words(eq_cap),
            f"stock limit = {EQUITY_CAP_SHORT:.0%} + {EQUITY_CAP_LONG - EQUITY_CAP_SHORT:.0%} × min(horizon, "
            f"{LONG_HORIZON}) ÷ {LONG_HORIZON}"))
    buckets = _default_buckets(eq_cap)
    standard = dict(buckets)
    limit_reasons, notes = _personal_limits(p, buckets)
    personal_step = step("personal_limits", "Limits from your personal details", f"{len(limit_reasons)} applied",
                         " ".join(limit_reasons)) if limit_reasons else None
    rules = [f"no fund above {p.max_weight:.0%}", "positions under 2% dropped",
             f"real assets ≤ {REAL_ASSETS_CAP:.0%}", f"crypto ≤ {CRYPTO_CAP:.0%}"]
    if p.min_esg_score is not None:
        rules.append(f"average ESG score ≥ {p.min_esg_score:.0f}")
    if p.excluded_tickers:
        rules.append(f"{len(p.excluded_tickers)} funds excluded at your request")
    rules_step = step("rules", "Diversification and preference rules", f"max {p.max_weight:.0%} per fund",
                      "Applied to every client: " + "; ".join(rules) + ".")
    unused = []
    if p.account_type:
        unused.append("Account type: used to check your contribution limit, not to choose funds.")
    if p.annual_income is not None:
        unused.append("Income: only used for contribution limits. What you add each year (your savings) is what "
                      "counts toward your goals, so income isn't counted twice.")
    if not p.reinvest_dividends:
        unused.append("Dividends paid out: lowers projected growth, not the mix.")
    spec = PortfolioSpec(
        risk_aversion=lam,
        bucket_bounds=buckets,
        max_weight=p.max_weight,
        min_esg_score=p.min_esg_score,
        excluded_tickers=p.excluded_tickers,
        reasons=reasons + limit_reasons + notes,
        stats={"horizon_years": hz, "funded_ratio": funded, "tolerance_used": tolerance,
               "required_real_return": req, "willingness": p.risk_tolerance, "capacity": capacity},
        trace=trace + ([personal_step] if personal_step else []) + [rules_step],
        unused=unused,
        risk_budget=eq_cap,
    )
    if buckets != standard:
        relaxed = step("personal_limits", "Limits from your personal details", "not applied", RELAXED_NOTE)
        spec.fallback = replace(spec, bucket_bounds=standard, reasons=reasons + [RELAXED_NOTE] + notes,
                                trace=trace + [relaxed, rules_step])
    return spec


def institutional_spec(p: InstitutionalProfile) -> PortfolioSpec:
    """Takes an InstitutionalProfile; returns its PortfolioSpec."""
    reasons, stats, hedge = [], {}, {}
    tolerance = p.risk_tolerance

    if p.kind == "pension":
        if not p.liabilities:
            raise ValueError(f"{p.name}: a pension needs liabilities.")
        hz = g.horizon(p.liabilities, 0)
        funded = p.assets / g.present_value(p.liabilities, 0)
        capacity = capacity_tolerance(funded)
        if capacity < tolerance:
            reasons.append(f"Risk tolerance lowered from {tolerance:.1f} to {capacity:.1f}: plan is {funded:.0%} funded.")
            tolerance = capacity
        hedge = {p.liability_proxy: 1.0 / funded}
        reasons.append(
            f"Risk measured against liabilities: each $1 of assets backs ${1 / funded:.2f} of promised "
            f"benefits, which move like {p.liability_proxy}, so holding {p.liability_proxy} reduces risk."
        )
        buckets = _default_buckets(equity_cap(hz))
        reasons.append(f"Equity capped at {equity_cap(hz):.0%}: benefits are paid {hz:.1f} years out on average.")
        stats.update(horizon_years=hz, funded_ratio=funded)
    elif p.kind == "endowment":
        hz = float("inf")
        buckets = _default_buckets(equity_cap(hz))
        bond_floor = min(ENDOWMENT_LIQUIDITY_YEARS * p.spending_rate, 1.0)
        buckets["bonds"] = (bond_floor, 1.0)
        reasons.append(f"Perpetual horizon, so equity can go up to {equity_cap(hz):.0%}.")
        reasons.append(
            f"At least {bond_floor:.0%} in bonds: {ENDOWMENT_LIQUIDITY_YEARS} years of "
            f"{p.spending_rate:.1%} spending, so payouts never force selling stocks in a crash."
        )
        stats.update(horizon_years=hz, required_real_return=p.spending_rate)
    else:
        raise ValueError(f"Unknown institution kind: {p.kind!r}")

    for bucket, bounds in p.policy_ranges.items():
        buckets[bucket] = bounds
        reasons.append(f"{bucket} kept between {bounds[0]:.0%} and {bounds[1]:.0%} by the investment policy.")

    stats["tolerance_used"] = tolerance
    return PortfolioSpec(
        risk_aversion=tolerance_to_risk_aversion(tolerance),
        bucket_bounds=buckets,
        max_weight=p.max_weight,
        min_esg_score=p.min_esg_score,
        excluded_tickers=p.excluded_tickers,
        liability_hedge=hedge,
        reasons=reasons,
        stats=stats,
    )


def profile_to_spec(profile) -> PortfolioSpec:
    """Takes any client profile; returns its PortfolioSpec."""
    if isinstance(profile, IndividualProfile):
        return individual_spec(profile)
    if isinstance(profile, InstitutionalProfile):
        return institutional_spec(profile)
    raise TypeError(f"Unsupported profile type: {type(profile).__name__}")
