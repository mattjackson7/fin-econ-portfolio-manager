"""The shapes of every figure the dashboard displays.

Pages never read CSV files or call models/ directly. They ask a PortfolioSource (source.py)
for one of the types below, and draw it. That keeps three things apart:

    models/            calculations (estimation, optimizer, backtests, metrics)
    app/services/      data handling: these contracts, the source, the client's answers
    app/ui, app/views  presentation

Realized and expected figures are different types on purpose, so a chart or table can never
present a model estimate as something that happened:

    Realized: what the portfolio actually did (from prices).        PerformanceHistory, Holding
    Expected: model estimates (expected returns, covariance).       RiskReturn, EfficientFrontier,
                                                                     GrowthProjection

Conventions match models/: weights and returns are fractions (0.05 = 5%); expected returns
and volatilities are annualized; weights are long-only and sum to 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import ClassVar

import pandas as pd


class Basis(str, Enum):
    """Whether a figure happened (realized) or is a model estimate (expected)."""

    REALIZED = "realized"
    EXPECTED = "expected"


# Windows for realized performance, in display order.
PERIODS = ("1M", "3M", "YTD", "1Y", "ALL")
# Horizons for growth projections, in years.
HORIZONS = (1, 3, 5, 10, 20)


# ---- Realized ----
@dataclass(frozen=True)
class PortfolioValue:
    """Market value today and the realized return over each window in PERIODS."""

    basis: ClassVar[Basis] = Basis.REALIZED
    value: float
    as_of: date
    returns: dict[str, float] = field(default_factory=dict)  # {"YTD": 0.031, ...}
    invested: float | None = None  # what went in at the start of the demo account (Jan 2024)


@dataclass(frozen=True)
class PerformanceHistory:
    """Realized cumulative return over a window, optionally beside a benchmark.

    cumulative: indexed by date; growth since the window's start minus 1 (0.05 = up 5%).
    """

    basis: ClassVar[Basis] = Basis.REALIZED
    cumulative: pd.Series
    benchmark: pd.Series | None = None
    benchmark_name: str | None = None


@dataclass(frozen=True)
class Holding:
    """One fund held. realized_return is since purchase."""

    basis: ClassVar[Basis] = Basis.REALIZED
    ticker: str
    name: str
    asset_class: str
    category: str
    weight: float
    value: float | None = None
    realized_return: float | None = None


@dataclass(frozen=True)
class Slice:
    label: str
    weight: float


@dataclass(frozen=True)
class Exposure:
    """Portfolio weights grouped one way (asset class, category). Slices sum to 1."""

    by: str
    slices: tuple[Slice, ...]


@dataclass(frozen=True)
class RealizedStats:
    """Performance actually achieved over a window (models/metrics.performance_summary)."""

    basis: ClassVar[Basis] = Basis.REALIZED
    annual_return: float
    volatility: float
    sharpe: float
    max_drawdown: float


# ---- Expected ----
@dataclass(frozen=True)
class RiskReturn:
    """A portfolio's position in risk-return space, from expected returns and covariance."""

    basis: ClassVar[Basis] = Basis.EXPECTED
    expected_return: float
    volatility: float
    sharpe: float | None = None


@dataclass(frozen=True)
class FundPoint:
    """One eligible fund on its own, in risk-return space."""

    ticker: str
    volatility: float
    expected_return: float


@dataclass(frozen=True)
class EfficientFrontier:
    """Mean-variance frontier: the lowest volatility for each level of expected return.

    The frontier is of risky assets only; T-bill funds are the risk-free asset. The capital market line
    runs from risk_free_rate through the tangency portfolio (the frontier point with the best Sharpe ratio
    at that rate). Sharpe ratios use risk_free_rate."""

    basis: ClassVar[Basis] = Basis.EXPECTED
    volatility: tuple[float, ...]
    expected_return: tuple[float, ...]
    current: RiskReturn | None = None
    optimal: RiskReturn | None = None  # the portfolio the optimizer chose
    risk_free_rate: float | None = None  # draws the risk-free line and the capital market line when given
    tangency: RiskReturn | None = None
    min_variance: RiskReturn | None = None
    funds: tuple[FundPoint, ...] = ()
    placement: "CmlPlacement | None" = None  # where the optimized portfolio sits against the CML


@dataclass(frozen=True)
class CmlPlacement:
    """The optimized portfolio against the capital market line (models/frontier.complete_portfolio).
    y_star: the textbook optimal share in the tangency portfolio, (E[r_T] - r_f) / (lambda sigma_T^2).
    on_cml: it has the tangency's Sharpe ratio, so the same risk and return as y in the tangency portfolio
    and 1 - y in T-bills. beyond: riskier than the tangency portfolio (the CML there needs borrowing)."""

    y_star: float
    y: float
    on_cml: bool
    beyond: bool
    sharpe: float
    tangency_sharpe: float
    risk_aversion: float


@dataclass(frozen=True)
class RiskFreeRate:
    """The risk-free rate in use: the market's 3-month T-bill yield, or the client's override."""

    rate: float
    market_rate: float
    as_of: date
    source: str
    live: bool  # the market rate came from today's data, not the saved fallback
    overridden: bool


@dataclass(frozen=True)
class Optimization:
    """The current portfolio next to the one the optimizer recommends.

    Built from models.portfolio.build_portfolio (target weights, expected returns,
    explanation) and the covariance in models.estimation.
    """

    basis: ClassVar[Basis] = Basis.EXPECTED
    current_weights: pd.Series  # by ticker
    target_weights: pd.Series  # by ticker
    current: RiskReturn
    optimized: RiskReturn
    frontier: EfficientFrontier
    explanation: tuple[str, ...] = ()


@dataclass(frozen=True)
class GrowthProjection:
    """Projected portfolio value by year: the median path and a likely range."""

    basis: ClassVar[Basis] = Basis.EXPECTED
    years: tuple[int, ...]  # calendar years
    median: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    likelihood: float = 0.8  # share of outcomes between lower and upper
    annual_return: float | None = None  # median compound annual growth


@dataclass(frozen=True)
class GoalOutlook:
    """How one goal from the client's profile is tracking (models/goals.py)."""

    basis: ClassVar[Basis] = Basis.EXPECTED
    name: str
    probability: float  # chance of meeting it on the plan (the optimized portfolio), in today's dollars
    # The goal itself. Amounts are in today's dollars (the simulation is after inflation); amount_then is the
    # same first payment in the dollars of the year it is paid, at the assumed inflation, for saying so.
    amount: float | None = None
    start_age: float | None = None
    end_age: float | None = None
    payments_per_year: int = 1
    essential: bool = True
    amount_then: float | None = None
    year_paid: int | None = None


# ---- Proposals and analysis ----
@dataclass(frozen=True)
class ProposedTrade:
    """A change the manager proposes. Reviewed here; never executed by the dashboard."""

    ticker: str
    name: str
    current_weight: float
    target_weight: float
    reason: str  # e.g. "quarterly review", "shock review", "drift above 5%"

    @property
    def change(self) -> float:
        return self.target_weight - self.current_weight


def turnover(trades: list[ProposedTrade]) -> float:
    """Share of the portfolio traded: half the sum of absolute weight changes."""
    return sum(abs(t.change) for t in trades) / 2


@dataclass(frozen=True)
class Assessment:
    """A short written assessment of the portfolio.

    source says who wrote it: "model" for text assembled from model output (spec.reasons,
    the explanation from build_portfolio), "assistant" for the planned Claude chat. Either way
    every figure quoted must come from the models.
    """

    headline: str
    detail: str | None = None
    source: str = "model"


# ---- Risk ----
@dataclass(frozen=True)
class DecisionStep:
    """One decision in the chain from the client's answers to the portfolio (models/spec.py trace)."""

    key: str  # stable id, e.g. "capacity", so two builds can be compared step by step
    step: str  # title
    value: str  # the result, in a few words ("6.8 of 10")
    detail: str  # why, in a sentence or two
    formula: str | None = None


@dataclass(frozen=True)
class DecisionChange:
    """A decision whose result changed since the previously shown portfolio."""

    step: str
    before: str | None  # None: a new step (e.g. dependents were just added)
    after: str | None  # None: the step no longer applies
    detail: str = ""  # why, now
    key: str = ""  # the step's stable id (DecisionStep.key)


@dataclass(frozen=True)
class DecisionTrail:
    """Why the target portfolio is what it is: the decisions in order, the resulting mix (expected:
    the model's target, not the drifted holdings), and what changed since the last portfolio shown."""

    steps: tuple[DecisionStep, ...]
    mix: tuple[Slice, ...]  # target weight per asset class
    top: tuple[tuple[str, str, float], ...]  # (ticker, name, target weight), largest first
    unused: tuple[str, ...] = ()  # answers that don't change the mix, and why
    changes: tuple[DecisionChange, ...] = ()
    mix_before: tuple[Slice, ...] | None = None  # the previous portfolio's mix, if there was one
    basis: ClassVar[Basis] = Basis.EXPECTED


@dataclass(frozen=True)
class TailRisk:
    """Value at risk and expected shortfall (CVaR) of one portfolio, as positive loss fractions."""

    var: float  # historical simulation
    es: float
    var_parametric: float  # normal model, from the optimizer's expected returns and covariance
    es_parametric: float


@dataclass(frozen=True)
class RiskMeasures:
    """Downside risk of the current and optimized portfolios (models/risk_measures.py).

    Historical figures are realized-data simulations of today's weights; parametric ones are
    model estimates. returns holds the current portfolio's simulated returns for the histogram."""

    basis: ClassVar[Basis] = Basis.EXPECTED
    confidence: float
    horizon_days: int
    horizon_label: str
    value: float  # dollars the figures apply to (today's account value)
    current: TailRisk
    optimized: TailRisk
    returns: pd.Series
    start: date
    end: date
    days: int
    short_history: bool


@dataclass(frozen=True)
class FxExposure:
    """Currency exposure for a U.S. investor and the minimum-variance hedge (models/fx.py)."""

    basis: ClassVar[Basis] = Basis.EXPECTED
    currency_exposure: float  # moves like this share of the portfolio held in foreign currency
    hedge_ratio: float  # minimum-variance hedge, as a share of the portfolio
    safe_haven_part: float  # hedge_ratio - currency_exposure
    foreign_share: float  # weight in funds that hold foreign markets
    volatility: float
    volatility_currency_hedged: float
    volatility_min_variance: float
    as_of: date
    weeks: int
    by_fund: tuple[tuple[str, float, float], ...]  # (ticker, weight, currency exposure)
    explanation: tuple[str, ...]


# ---- Scenarios ----
@dataclass(frozen=True)
class FundImpact:
    ticker: str
    name: str
    weight: float
    fund_return: float
    contribution: float


@dataclass(frozen=True)
class FactorImpact:
    label: str
    move: str  # e.g. "+3.00 pts" or "−30%"
    contribution: float
    implied: bool = False  # moved only as a typical co-move


@dataclass(frozen=True)
class GoalChange:
    name: str
    before: float
    after: float


@dataclass(frozen=True)
class ScenarioOutcome:
    """A shock applied to a copy of the portfolio (models/shocks.py). The real portfolio is unchanged.

    impact is the immediate return; history is the account's realized value so far; base and
    shocked are projections of the value from today without and with the shock."""

    basis: ClassVar[Basis] = Basis.EXPECTED
    name: str
    description: str
    portfolio: str  # "current" or "optimized"
    impact: float
    value_before: float
    funds: tuple[FundImpact, ...]
    factors: tuple[FactorImpact, ...]
    explanation: tuple[str, ...]
    kind: str  # "factor" or "historical"
    history: pd.Series | None = None
    base: GrowthProjection | None = None
    shocked: GrowthProjection | None = None
    goals: tuple[GoalChange, ...] = ()

    @property
    def value_after(self) -> float:
        return self.value_before * (1 + self.impact)


# ---- Funds ----
@dataclass(frozen=True)
class FundDetail:
    """Facts about one fund, and its realized return over the last year."""

    ticker: str
    name: str
    issuer: str | None
    asset_class: str
    category: str
    expense_ratio: float | None  # percent, e.g. 0.03
    esg_score: float | None
    assets_millions: float | None
    inception: str | None
    morningstar: float | None
    client_weight: float | None
    fact_url: str | None
    one_year: pd.Series | None  # cumulative return over the last year (realized)
