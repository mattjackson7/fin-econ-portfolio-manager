"""Tests for shock- and drift-triggered rebalancing in walk_forward."""
import numpy as np
import pandas as pd

from models.backtest import DRIFT, MACRO, SCHEDULED, SHOCK, walk_forward
from models.evaluate import run_backtests, summary_table, trades_table

DAYS = pd.bdate_range("2020-01-01", periods=400)


def half_half(window):
    return pd.Series(0.5, index=window.columns)


def test_no_calendar_and_no_triggers_trades_once():
    r = pd.DataFrame(0.001, index=DAYS, columns=["A", "B"])
    log = []
    _, targets, _ = walk_forward(r, half_half, lookback=100, rebalance_every=None, reasons=log)
    assert len(targets) == 1 and log == [(DAYS[100], SCHEDULED)]


def test_drift_trades_back_to_the_same_target_without_re_estimating():
    r = pd.DataFrame({"A": 0.004, "B": 0.0}, index=DAYS)  # A keeps rising, so the mix drifts
    calls, log = [], []

    def strategy(window):
        calls.append(window.index[-1])
        return half_half(window)

    _, targets, _ = walk_forward(r, strategy, lookback=100, rebalance_every=None, drift_threshold=0.05, reasons=log)
    drift_trades = [d for d, why in log if why == DRIFT]
    assert len(calls) == 1 and len(drift_trades) >= 2  # re-weighted several times, estimated once
    assert np.allclose(targets.loc[drift_trades], 0.5)


def test_shock_triggers_an_immediate_review_using_only_past_data():
    r = pd.DataFrame({"A": 0.0, "B": 0.0}, index=DAYS)
    r.iloc[250:255, 0] = -0.05  # A falls ~23% over a week: portfolio about -12%
    seen, log = [], []

    def strategy(window):
        seen.append(window.index[-1])
        return half_half(window)

    walk_forward(r, strategy, lookback=100, rebalance_every=None, shock_threshold=0.10, reasons=log)
    shock_days = [d for d, why in log if why == SHOCK]
    assert len(shock_days) == 1 and DAYS[252] <= shock_days[0] <= DAYS[256]
    assert all(s < d for s, (d, _) in zip(seen, log))  # each review saw only earlier days


def test_reasons_are_kept_and_counted():
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.normal(0, 0.02, (400, 2)), index=DAYS, columns=["A", "B"])
    results = run_backtests(r, {"calendar": half_half,
                                "triggers": (half_half, {"drift_threshold": 0.02, "shock_threshold": 0.05})},
                            parallel=False, lookback=100, rebalance_every=63)
    trades = trades_table(results)
    assert trades.loc["calendar", SCHEDULED] == len(results["calendar"].targets)
    assert trades.loc["triggers"].sum() > trades.loc["calendar"].sum()
    table = summary_table(results)
    assert table.loc["triggers", "Trades per year"] > table.loc["calendar", "Trades per year"]


def test_macro_signal_triggers_a_review_when_it_moves_enough():
    r = pd.DataFrame({"A": 0.0, "B": 0.0}, index=DAYS)
    signal = pd.Series(2.0, index=DAYS)
    signal.iloc[250:] = 2.3  # small move: no review
    signal.iloc[300:] = 2.8  # 0.8 points since the last review: review
    log = []
    walk_forward(r, half_half, lookback=100, rebalance_every=None, review_signal=signal, signal_threshold=0.5,
                 reasons=log)
    macro_days = [d for d, why in log if why == MACRO]
    assert macro_days == [DAYS[300]]
