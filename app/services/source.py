"""Where the dashboard gets its numbers.

Every page calls get_source() and asks it for the contracts in contracts.py. A method returns
None (or an empty list) when it has nothing real to give, and the page shows an empty state.
Nothing here invents a figure.

To connect the models, write a class with these methods that calls models/ (and reads the
saved tables in report/results/ for backtests), then return it from get_source(). No page
needs to change.
"""
from __future__ import annotations

from typing import Protocol

import pandas as pd

from services.contracts import (
    Assessment,
    DecisionTrail,
    EfficientFrontier,
    Exposure,
    FundDetail,
    FxExposure,
    GoalOutlook,
    GrowthProjection,
    Holding,
    Optimization,
    PerformanceHistory,
    PortfolioValue,
    ProposedTrade,
    RealizedStats,
    RiskFreeRate,
    RiskMeasures,
    ScenarioOutcome,
)

RF_OVERRIDE = "rf_override"  # session_state: the risk-free rate the client chose on Optimize (a fraction)


class PortfolioSource(Protocol):
    """What the dashboard can ask for. intake is the client's answers (services/profile.py)."""

    connected: bool

    # Realized
    def value(self) -> PortfolioValue | None: ...
    def performance(self, period: str) -> PerformanceHistory | None: ...
    def realized_stats(self, period: str) -> RealizedStats | None: ...
    def holdings(self) -> list[Holding]: ...
    def exposure(self, by: str) -> Exposure | None: ...

    # Expected
    def frontier(self) -> EfficientFrontier | None: ...
    def optimization(self, intake: dict) -> Optimization | None: ...
    def projection(self, intake: dict, years: int) -> GrowthProjection | None: ...
    def goal_outlook(self, intake: dict) -> list[GoalOutlook]: ...
    def risk_free(self) -> RiskFreeRate | None: ...
    def risk_measures(self, confidence: float, horizon_days: int) -> RiskMeasures | None: ...
    def fx_exposure(self, which: str = "current") -> FxExposure | None: ...
    def scenario(self, preset: str | None = None, shock: dict | None = None, co_move: bool = True,
                 portfolio: str = "optimized") -> ScenarioOutcome | None: ...  # a copy; never changes the portfolio
    def fund_detail(self, ticker: str) -> FundDetail | None: ...

    # Proposals, evidence and analysis
    def proposed_trades(self) -> list[ProposedTrade]: ...
    def benchmark_comparison(self) -> pd.DataFrame | None: ...  # evaluate.summary_table
    def stress_tests(self) -> pd.DataFrame | None: ...  # evaluate.crisis_table
    def rate_sensitivity(self) -> pd.DataFrame | None: ...  # macro.scenario_impact
    def assessment(self) -> Assessment | None: ...
    def decision_trail(self) -> DecisionTrail | None: ...  # why the target is what it is, and what changed
    def problem(self) -> str | None: ...  # why no portfolio could be built from complete answers, if so


class NotConnected:
    """The source until the models are connected: has no data, so every page shows its empty state."""

    connected = False

    def value(self): return None
    def performance(self, period): return None
    def realized_stats(self, period): return None
    def holdings(self): return []
    def exposure(self, by): return None
    def frontier(self): return None
    def optimization(self, intake): return None
    def projection(self, intake, years): return None
    def goal_outlook(self, intake): return []
    def risk_free(self): return None
    def risk_measures(self, confidence, horizon_days): return None
    def fx_exposure(self, which="current"): return None
    def scenario(self, preset=None, shock=None, co_move=True, portfolio="optimized"): return None
    def fund_detail(self, ticker): return None
    def proposed_trades(self): return []
    def benchmark_comparison(self): return None
    def stress_tests(self): return None
    def rate_sensitivity(self): return None
    def assessment(self): return None
    def decision_trail(self): return None
    def problem(self): return None


def get_source() -> PortfolioSource:
    """Returns the data source every page reads from: the models (services/model_source.py)
    when the data files are present, otherwise NotConnected."""
    from services import model_source  # imported here so the pages still load without models/ data

    return model_source.ModelSource() if model_source.available() else NotConnected()
