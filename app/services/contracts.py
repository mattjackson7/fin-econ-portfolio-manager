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
class EfficientFrontier:
    """Mean-variance frontier: the lowest volatility for each level of expected return."""

    basis: ClassVar[Basis] = Basis.EXPECTED
    volatility: tuple[float, ...]
    expected_return: tuple[float, ...]
    current: RiskReturn | None = None
    optimal: RiskReturn | None = None  # the portfolio the optimizer chose
    risk_free_rate: float | None = None  # draws the capital market line when given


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
    probability: float  # chance of meeting it on the current plan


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
