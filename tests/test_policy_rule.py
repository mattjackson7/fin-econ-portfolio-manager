"""Tests for the Fed project's public rule as used here (models/policy_rule.py)."""
from pathlib import Path

import pandas as pd
import pytest

from models import policy_rule as pr
from models.macro import rule_scenario
from models.shocks import PRESETS

pytestmark = pytest.mark.skipif(not (Path(pr.DIR) / "sho_params.json").exists(), reason="no Fed project files")


def test_reproduces_the_fed_project_rule():
    h = pr.history().dropna(subset=["sho", "rstar"])
    for _, row in h.tail(20).iterrows():  # the Fed project's own inputs give its own rule rate
        assert pr.rule_rate(row["infl"], row["unrate"], row["u_star"], row["rstar"]) == pytest.approx(row["sho"], abs=1e-6)


def test_data_surprises_move_the_rate_by_the_rule():
    p = pr.params()
    assert pr.data_to_rate(1.0) == pytest.approx(1 + p["phi_pi"])  # inflation counts directly and via the gap
    assert pr.data_to_rate(0.0, 1.0) == pytest.approx(-p["phi_n"])
    shock = rule_scenario(inflation=1.0)
    assert shock["policy_rate"] == pytest.approx(1 + p["phi_pi"]) and shock["yield_10y"] > 0
    assert PRESETS["rule_stagflation"].shock["policy_rate"] == pytest.approx(pr.data_to_rate(3.0, 2.0))


def test_path_returns_to_the_long_run_rate():
    now = pr.RuleNow(rate=0, actual=0, inflation=4.0, unemployment=4.0, natural_unemployment=4.5, r_star=1.0,
                     as_of=pd.Timestamp("2026-01-01").date())
    path = pr.path(now, quarters=200)
    assert path["rate"].iloc[0] > path["rate"].iloc[-1]
    assert path["rate"].iloc[-1] == pytest.approx(pr.long_run_rate(now), abs=0.05)
    assert path["rate"].iloc[-1] <= pr.average_rate(30, now) <= path["rate"].iloc[0]
    assert 0 < pr.cash_rate_for_horizon(30) < 0.2


def test_our_rule_series_tracks_the_fed_projects():
    q = pr.quarterly_rule()["rule"]
    h = pr.history()["sho"].dropna()
    h.index = h.index + pd.offsets.QuarterEnd(0)
    both = pd.concat([q, h], axis=1, sort=True).dropna()
    assert both.corr().iloc[0, 1] > 0.98


def test_signal_only_uses_data_already_published():
    q = pr.quarterly_rule()["rule"]
    quarter_end = q.index[-2]
    s = pr.signal(pd.DatetimeIndex([quarter_end + pd.Timedelta(days=10), quarter_end + pd.DateOffset(months=1, days=2)]))
    assert s.iloc[0] == pytest.approx(q.iloc[-3])  # ten days after the quarter: its data aren't out yet
    assert s.iloc[1] == pytest.approx(q.iloc[-2])  # a month later they are
