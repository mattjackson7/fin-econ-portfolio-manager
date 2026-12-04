"""Measuring a client's risk aversion from a few continuous answers.

The optimizer needs one number, risk aversion (lambda in "expected return - lambda/2 x variance").
Each answer below measures it directly with a textbook formula, so there is no points table:

  max_loss               the largest fall the client could live with in a bad year (1 in 20),
                         as a fraction of savings. A 1-in-20 fall is about 1.645 volatilities, so
                         the client accepts volatility L / 1.645. In our model the portfolio chosen
                         by risk aversion lambda has volatility = market Sharpe ratio / lambda, so
                             lambda = MARKET_SHARPE x 1.645 / L
  certainty_equivalent   for a 50/50 bet where savings rise BET_UP or fall BET_DOWN, the guaranteed
                         gain the client would take instead. By definition of risk aversion,
                             certain gain = expected gain - lambda/2 x variance, so
                             lambda = 2 x (expected gain - certain gain) / variance
  max_loss_dollars       the same bad-year question in the client's own dollars (people often
                         answer dollars differently from percentages); divided by their savings
                         it is used exactly like max_loss.

Fewest questions: two answers are enough when they agree (within a factor of AGREEMENT); if they
disagree, one more measure is asked and all three are combined. The estimate is the geometric mean
of the measures (the average on a log scale, since risk aversion is a ratio).

The estimate is also shown on the dashboard's 1-10 scale, using the inverse of spec.py's mapping.
"""
import math

from models.spec import MARKET_RISK_AVERSION, MIDPOINT_TOLERANCE, TOLERANCE_POINTS_PER_HALVING

MARKET_SHARPE = 0.27  # reward per unit of risk of the reference portfolio in our equilibrium returns
BAD_YEAR_Z = 1.645  # a 1-in-20 bad year is 1.645 standard deviations below normal
BET_UP, BET_DOWN = 0.30, 0.15  # the 50/50 bet: savings rise 30% or fall 15%
AGREEMENT = 1.5  # two measures agree if neither is more than 1.5 times the other
LAMBDA_RANGE = (0.25, 20.0)  # estimates are kept inside this range

# The order to ask in: the most intuitive question first, the tie-breaker last.
MEASURES = ("max_loss", "certainty_equivalent", "max_loss_dollars")


def _clip(lam: float) -> float:
    return min(max(lam, LAMBDA_RANGE[0]), LAMBDA_RANGE[1])


def from_max_loss(loss: float) -> float:
    """Takes the largest bad-year (1-in-20) loss the client accepts, as a fraction; returns lambda."""
    return _clip(MARKET_SHARPE * BAD_YEAR_Z / loss)


def from_certainty_equivalent(certain: float, up: float = BET_UP, down: float = BET_DOWN) -> float:
    """Takes the guaranteed gain the client would take instead of a 50/50 bet (+up / -down), as a
    fraction; returns lambda."""
    mean = (up - down) / 2
    variance = ((up + down) / 2) ** 2
    return _clip(2 * (mean - certain) / variance)


def measures(intake: dict) -> dict:
    """Takes an intake; returns {measure: lambda} for every risk answer given so far."""
    out = {}
    if intake.get("max_loss") is not None:
        out["max_loss"] = from_max_loss(intake["max_loss"])
    if intake.get("certainty_equivalent") is not None:
        out["certainty_equivalent"] = from_certainty_equivalent(intake["certainty_equivalent"])
    dollars, wealth = intake.get("max_loss_dollars"), intake.get("investable_assets")
    if dollars is not None and wealth:
        out["max_loss_dollars"] = from_max_loss(min(max(dollars / wealth, 0.01), 1.0))
    return out


def agree(values) -> bool:
    """True when the largest and smallest of the lambdas are within a factor of AGREEMENT."""
    return max(values) / min(values) <= AGREEMENT


def settled(intake: dict) -> bool:
    """True when the answers pin down risk aversion: two that agree, or three."""
    m = measures(intake)
    return len(m) >= 3 or (len(m) == 2 and agree(m.values()))


def needed(intake: dict) -> list:
    """Takes an intake; returns the risk measures still worth asking for, most useful first
    (empty once settled). Two are needed; a third only if the first two disagree."""
    if settled(intake):
        return []
    have = measures(intake)
    unanswered = [m for m in MEASURES if intake.get(m) is None]
    if not intake.get("investable_assets"):  # a dollar loss means nothing without the savings amount
        unanswered = [x for x in unanswered if x != "max_loss_dollars"]
    return unanswered[: max(2 - len(have), 1)]


def risk_aversion(intake: dict) -> float | None:
    """Takes an intake; returns the estimated lambda (geometric mean of the measures), or None if
    no risk answer has been given."""
    m = measures(intake)
    if not m:
        return None
    return math.exp(sum(math.log(v) for v in m.values()) / len(m))


def to_tolerance(lam: float) -> float:
    """Takes lambda; returns the 1-10 tolerance that spec.py maps back to the same lambda."""
    tol = MIDPOINT_TOLERANCE - TOLERANCE_POINTS_PER_HALVING * math.log2(lam / MARKET_RISK_AVERSION)
    return min(max(tol, 1.0), 10.0)


def tolerance(intake: dict) -> float | None:
    """Takes an intake; returns the client's 1-10 risk tolerance from their answers, or None."""
    lam = risk_aversion(intake)
    return None if lam is None else to_tolerance(lam)


def describe(intake: dict) -> dict:
    """Takes an intake; returns what each answer implies and where the estimate stands (for the
    assistant and the Settings page)."""
    m = measures(intake)
    return {
        "implied_risk_aversion": {k: round(v, 2) for k, v in m.items()},
        "estimate_risk_aversion": None if not m else round(risk_aversion(intake), 2),
        "tolerance_1_to_10": None if not m else round(tolerance(intake), 1),
        "settled": settled(intake),
        "answers_disagree": len(m) == 2 and not agree(m.values()),
        "still_needed": needed(intake),
    }
