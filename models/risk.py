"""Measuring a client's risk aversion from whatever they say about risk.

The optimizer needs one number, risk aversion (lambda in "expected return - lambda/2 x variance").
People describe their attitude to risk in many ways, so each common way is a kind of evidence with
a one-line formula that converts it to lambda. In our model the portfolio chosen with risk aversion
lambda has volatility = Sharpe / lambda and expected return above cash = Sharpe^2 / lambda (Sharpe =
the reference portfolio's reward per unit of risk), which gives most of the formulas:

  max_loss             largest fall they could live with in a bad (1-in-20) year, as a fraction.
                       A 1-in-20 fall is 1.645 volatilities:  lambda = Sharpe x 1.645 / loss
  max_loss_dollars     the same in dollars; divided by their savings, used like max_loss
  target_return        the yearly return they hope for (nominal).  Above cash it must equal
                       Sharpe^2 / lambda:  lambda = Sharpe^2 / (target - cash rate)
  target_volatility    the yearly ups and downs (standard deviation) they are comfortable with:
                       lambda = Sharpe / volatility
  stock_share          the share in stocks they'd like. Volatility is about share x stock
                       volatility:  lambda = Sharpe / (share x STOCK_VOLATILITY)
  certainty_equivalent the smallest guaranteed gain they'd accept instead of a 50/50 bet (savings +30% /
                       -15%), i.e. the gain at which they can't choose between the two. By definition of
                       risk aversion:  lambda = 2 x (expected gain - certain gain) / variance.
                       "I'd take a sure 2% over the bet" is NOT this number: it only says their indifference
                       point is at or below 2% (and a sure 2% is already a lot to give up: the bet averages
                       +7.5%), so recording 0.02 would read them as aggressive. Record bet_preference instead.
  bet_preference       which they'd usually pick when offered a sure, smaller gain or a riskier chance at a
                       bigger one (always_sure, usually_sure, either, usually_bet, always_bet): a description
                       of themselves in words, converted like a self-rating (always_sure = 2.5 on the 1-10
                       scale, each step 1.5 points, always_bet = 8.5)
  self_rating          how they rate themselves from 1 (very cautious) to 10 (very aggressive),
                       converted with the dashboard's 1-10 scale (spec.tolerance_to_risk_aversion)

Fewest questions: any two kinds that agree (within a factor of AGREEMENT) settle it; if they
disagree, one more of any kind is needed and all are combined. The estimate is the geometric mean
of the lambdas (the average on a log scale, since risk aversion is a ratio).
"""
import math

from models.spec import (
    MARKET_RISK_AVERSION, MIDPOINT_TOLERANCE, TOLERANCE_POINTS_PER_HALVING, tolerance_to_risk_aversion,
)

MARKET_SHARPE = 0.41  # reward per unit of risk of the reference portfolio (spec.MARKET_RISK_AVERSION x its volatility)
BAD_YEAR_Z = 1.645  # a 1-in-20 bad year is 1.645 standard deviations below normal
BET_UP, BET_DOWN = 0.30, 0.15  # the 50/50 bet: savings rise 30% or fall 15%
CASH_RATE = 0.035  # yearly return on cash, close to today's policy rate; returns above it need risk
STOCK_VOLATILITY = 0.16  # long-run yearly volatility of a broad stock portfolio
AGREEMENT = 1.5  # two measures agree if neither is more than 1.5 times the other
LAMBDA_RANGE = (0.25, 20.0)  # estimates are kept inside this range

# Every kind of evidence, in the order the assistant suggests asking for one (most natural first).
# Each entry: what it means (shown to the assistant) and how it is recorded.
KINDS = {
    "max_loss": "Largest fall in their savings they could live with in a really bad (1-in-20) year, as a fraction (0.2 = 20%).",
    "target_return": "The yearly return they hope for, as a fraction (0.08 = 8% a year).",
    "stock_share": "The share of their money they'd like in stocks, as a fraction (0.7 = 70%).",
    "certainty_equivalent": "For a 50/50 bet where their savings rise 30% or fall 15%, the SMALLEST guaranteed gain "
                            "they'd accept instead (where they're torn between the two), as a fraction (negative if "
                            "they'd pay to avoid the bet). Not for 'I'd take the sure X%': use bet_preference.",
    "self_rating": "How they rate their own risk tolerance from 1 (very cautious) to 10 (very aggressive).",
    "bet_preference": "Which they'd usually pick, a sure smaller gain or a riskier chance at a bigger one: "
                      "always_sure, usually_sure, either, usually_bet or always_bet.",
    "target_volatility": "The yearly ups and downs (standard deviation) they're comfortable with, as a fraction.",
    "max_loss_dollars": "Largest fall in a bad year they could live with, in dollars.",
}
MEASURES = tuple(KINDS)
# bet_preference answers, from most cautious, as points on the 1-10 self-rating scale
BET_PREFERENCES = {"always_sure": 2.5, "usually_sure": 4.0, "either": 5.5, "usually_bet": 7.0, "always_bet": 8.5}


def _clip(lam: float) -> float:
    return min(max(lam, LAMBDA_RANGE[0]), LAMBDA_RANGE[1])


def from_max_loss(loss: float) -> float:
    """Takes the largest bad-year (1-in-20) loss the client accepts, as a fraction; returns lambda."""
    return _clip(MARKET_SHARPE * BAD_YEAR_Z / max(loss, 1e-6))


def from_certainty_equivalent(certain: float, up: float = BET_UP, down: float = BET_DOWN) -> float:
    """Takes the guaranteed gain the client would take instead of a 50/50 bet (+up / -down), as a
    fraction; returns lambda."""
    mean = (up - down) / 2
    variance = ((up + down) / 2) ** 2
    return _clip(2 * (mean - certain) / variance)


def from_target_return(target: float, cash: float = CASH_RATE) -> float:
    """Takes the yearly return the client hopes for; returns the lambda whose portfolio expects it.
    Hoping for no more than cash means taking almost no risk (the top of LAMBDA_RANGE)."""
    excess = target - cash
    return LAMBDA_RANGE[1] if excess <= 0 else _clip(MARKET_SHARPE ** 2 / excess)


def from_target_volatility(volatility: float) -> float:
    """Takes the yearly volatility the client is comfortable with; returns lambda."""
    return _clip(MARKET_SHARPE / max(volatility, 1e-6))


def from_stock_share(share: float) -> float:
    """Takes the share in stocks the client would like; returns lambda."""
    return from_target_volatility(share * STOCK_VOLATILITY)


def from_self_rating(rating: float) -> float:
    """Takes a 1-10 self-rating; returns lambda on the dashboard's own scale."""
    return _clip(tolerance_to_risk_aversion(rating))


def from_bet_preference(choice: str) -> float:
    """Takes which the client usually picks, a sure gain or the bet (a BET_PREFERENCES key); returns lambda,
    read like a self-rating."""
    return from_self_rating(BET_PREFERENCES[choice])


CONVERT = {
    "max_loss": from_max_loss, "target_return": from_target_return, "stock_share": from_stock_share,
    "certainty_equivalent": from_certainty_equivalent, "self_rating": from_self_rating,
    "bet_preference": from_bet_preference, "target_volatility": from_target_volatility,
}


def measures(intake: dict) -> dict:
    """Takes an intake; returns {kind: lambda} for every kind of risk evidence given so far."""
    out = {k: f(intake[k]) for k, f in CONVERT.items() if intake.get(k) is not None}
    dollars, wealth = intake.get("max_loss_dollars"), intake.get("investable_assets")
    if dollars is not None and wealth:
        out["max_loss_dollars"] = from_max_loss(min(max(dollars / wealth, 0.01), 1.0))
    return out


def agree(values) -> bool:
    """True when the largest and smallest of the lambdas are within a factor of AGREEMENT."""
    return max(values) / min(values) <= AGREEMENT


def settled(intake: dict) -> bool:
    """True when the evidence pins down risk aversion: two kinds that agree, or three of any kind."""
    m = measures(intake)
    return len(m) >= 3 or (len(m) == 2 and agree(m.values()))


def still_needed(intake: dict) -> int:
    """How many more kinds of risk evidence are needed (0 once settled)."""
    if settled(intake):
        return 0
    return max(2 - len(measures(intake)), 1)


def needed(intake: dict) -> list:
    """Takes an intake; returns suggested kinds of evidence to ask for, as many as are still needed,
    most natural first (empty once settled). Any unanswered kind works equally well."""
    unanswered = [k for k in MEASURES if intake.get(k) is None]
    if not intake.get("investable_assets"):  # a dollar loss means nothing without the savings amount
        unanswered = [k for k in unanswered if k != "max_loss_dollars"]
    return unanswered[: still_needed(intake)]


def risk_aversion(intake: dict) -> float | None:
    """Takes an intake; returns the estimated lambda (geometric mean of the measures), or None if
    no risk evidence has been given."""
    m = measures(intake)
    if not m:
        return None
    return math.exp(sum(math.log(v) for v in m.values()) / len(m))


def to_tolerance(lam: float) -> float:
    """Takes lambda; returns the 1-10 tolerance that spec.py maps back to the same lambda."""
    tol = MIDPOINT_TOLERANCE - TOLERANCE_POINTS_PER_HALVING * math.log2(lam / MARKET_RISK_AVERSION)
    return min(max(tol, 1.0), 10.0)


def tolerance(intake: dict) -> float | None:
    """Takes an intake; returns the client's 1-10 risk tolerance from their evidence, or None."""
    lam = risk_aversion(intake)
    return None if lam is None else to_tolerance(lam)


def describe(intake: dict) -> dict:
    """Takes an intake; returns what each piece of evidence implies and where the estimate stands
    (for the assistant and the Settings page)."""
    m = measures(intake)
    return {
        "implied_tolerance_1_to_10": {k: round(to_tolerance(v), 1) for k, v in m.items()},
        "estimate_tolerance_1_to_10": None if not m else round(tolerance(intake), 1),
        "settled": settled(intake),
        "answers_disagree": len(m) >= 2 and not agree(m.values()) and not settled(intake),
        "more_evidence_needed": still_needed(intake),
        "any_of_these_kinds_counts": {k: KINDS[k] for k in MEASURES if intake.get(k) is None},
        "suggested_next": needed(intake),
    }
