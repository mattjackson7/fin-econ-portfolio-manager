"""Tests for the demo account, the efficient frontier and the goal projections."""
import numpy as np
import pandas as pd
import pytest

from models import account as acc
from models.frontier import efficient_frontier, estimates, risk_return
from models.goals import Goal
from models.portfolio import build_portfolio
from models.projection import goal_probabilities, growth_projection, real_return, simulate
from models.spec import PortfolioSpec

DAYS = pd.bdate_range("2023-01-02", periods=900)


def fixed_weights(window):
    return pd.Series({"A": 0.5, "B": 0.5})


def test_account_grows_from_the_amount_invested_and_tracks_drift():
    r = pd.DataFrame({"A": 0.001, "B": 0.0}, index=DAYS)
    a = acc.simulate_account(r, fixed_weights, invested=100_000, start="2024-01-02",
                             lookback=100, rebalance_every=None, drift_threshold=None, shock_threshold=None)
    assert a.values.iloc[-1] == pytest.approx(100_000 * (1 + acc.period_return(a, "ALL")))
    assert a.values.iloc[-1] > 100_000  # it grew; it isn't pinned to the amount entered
    assert a.weights["A"] > 0.5 > a.weights["B"]  # A grew, so it is now overweight
    assert acc.holding_returns(a)["A"] == pytest.approx((1.001) ** len(a.returns) - 1, rel=1e-6)
    assert acc.period_return(a, "ALL") == pytest.approx(a.values.iloc[-1] / (a.values.iloc[0] / (1 + a.returns.iloc[0])) - 1)


def test_review_due_follows_the_backtest_rules():
    r = pd.DataFrame({"A": 0.008, "B": 0.0}, index=DAYS)  # A gains ~40% in two months
    settings = {"lookback": 100, "rebalance_every": None, "drift_threshold": 0.05, "shock_threshold": None}
    a = acc.simulate_account(r.loc[:"2024-03-01"], fixed_weights, 1_000, start="2024-01-02", **{**settings, "drift_threshold": None})
    assert acc.review_due(a, settings) == acc.DRIFT  # weights have drifted more than 5%
    trades = acc.proposed_trades(a.weights, a.target, acc.DRIFT)
    assert set(trades.index) == {"A", "B"} and (trades["reason"] == "drift above 5%").all()
    assert trades["change"].sum() == pytest.approx(0, abs=1e-9)
    assert acc.review_due(a, {"rebalance_every": 10_000}) is None


def test_period_start_windows():
    idx = pd.bdate_range("2025-06-02", "2026-11-27")
    assert acc.period_start(idx, "YTD") == pd.Timestamp("2026-01-01") or acc.period_start(idx, "YTD").year == 2026
    assert acc.period_start(idx, "ALL") == idx[0]
    with pytest.raises(ValueError):
        acc.period_start(idx, "5Y")


def test_simulation_without_risk_is_exact():
    goals = [Goal("Car", 10_000, start=31), Goal("Too big", 1_000_000, start=33)]
    sim = simulate(wealth=100_000, goals=goals, age=30, expected_return=0.05, volatility=0.0, years=5,
                   annual_savings=1_000, savings_years=2, n_paths=10)
    assert sim.values[0, 1] == pytest.approx(100_000 * 1.05 + 1_000 - 10_000)
    probs = dict(goal_probabilities(sim))
    assert probs["Car"] == 1.0 and probs["Too big"] == 0.0
    p = growth_projection(sim, 3)
    assert len(p["median"]) == 4 and p["lower"][2] == pytest.approx(p["upper"][2])


def test_simulated_returns_have_the_right_average():
    sim = simulate(1.0, [], 30, expected_return=0.06, volatility=0.15, years=1, n_paths=200_000)
    assert sim.values[:, 1].mean() == pytest.approx(1.06, abs=0.002)
    assert real_return(0.0404) == pytest.approx(0.02, abs=1e-3)


def test_frontier_rises_with_risk_and_contains_the_client():
    rng = np.random.default_rng(0)
    tickers = [f"F{i}" for i in range(8)]
    factor = rng.normal(0, 0.01, (600, 1))
    r = pd.DataFrame(factor * np.linspace(0.1, 1.5, 8) + rng.normal(0, 0.004, (600, 8)),
                     index=pd.bdate_range("2020-01-01", periods=600), columns=tickers)
    universe = pd.DataFrame({"bucket": ["bonds"] * 3 + ["equity"] * 5, "esg_label": 0}, index=tickers)
    spec = PortfolioSpec(risk_aversion=3, bucket_bounds={"equity": (0, 0.8)}, max_weight=0.4)
    est = estimates(r, universe, spec, risk_free=0.03)
    f = efficient_frontier(est, spec)
    assert f["volatility"].is_monotonic_increasing and f["expected_return"].is_monotonic_increasing
    rr = risk_return(build_portfolio(r, universe, spec).weights, est)
    assert rr["expected_return"] >= 0.03
    near = np.interp(rr["volatility"], f["volatility"], f["expected_return"])
    assert rr["expected_return"] <= near + 1e-3  # on or just inside the frontier
