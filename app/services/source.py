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
    EfficientFrontier,
    Exposure,
    GoalOutlook,
    GrowthProjection,
    Holding,
    Optimization,
    PerformanceHistory,
    PortfolioValue,
    ProposedTrade,
    RealizedStats,
)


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

    # Proposals, evidence and analysis
    def proposed_trades(self) -> list[ProposedTrade]: ...
    def benchmark_comparison(self) -> pd.DataFrame | None: ...  # evaluate.summary_table
    def stress_tests(self) -> pd.DataFrame | None: ...  # evaluate.crisis_table
    def rate_sensitivity(self) -> pd.DataFrame | None: ...  # macro.scenario_impact
    def assessment(self) -> Assessment | None: ...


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
    def proposed_trades(self): return []
    def benchmark_comparison(self): return None
    def stress_tests(self): return None
    def rate_sensitivity(self): return None
    def assessment(self): return None


def get_source() -> PortfolioSource:
    """Returns the data source every page reads from: the models (services/model_source.py)
    when the data files are present, otherwise NotConnected."""
    from services import model_source  # imported here so the pages still load without models/ data

    return model_source.ModelSource() if model_source.available() else NotConnected()
