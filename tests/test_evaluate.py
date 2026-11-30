"""Tests for duplicate detection, minimum position size and the evaluation tools."""
import numpy as np
import pandas as pd
import pytest

from models import portfolio
from models.backtest import walk_forward
from models.benchmarks import equal_weight
from models.evaluate import buy_and_hold, crisis_stats, crisis_table, rebalancing_table, run_backtests, summary_table
from models.portfolio import build_portfolio
from models.spec import PortfolioSpec
from models.universe import mark_duplicates

DATES = pd.bdate_range("2015-01-01", periods=600)


def test_duplicates_grouped_within_same_kind_and_longest_history_kept(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.01, len(DATES))
    r = pd.DataFrame({
        "OLD": base, "NEW": base + rng.normal(0, 0.0003, len(DATES)),  # same investment, NEW launched later
        "ESGV": base + rng.normal(0, 0.0003, len(DATES)),  # same returns but an ESG fund: never merged
        "OTHER": rng.normal(0, 0.01, len(DATES)),
    }, index=DATES)
    r.iloc[:100, 1] = np.nan
    prices = (1 + r.fillna(0)).cumprod().where(r.notna())
    u = pd.DataFrame({"ticker": ["NEW", "OLD", "ESGV", "OTHER"], "category": "us_equity",
                      "esg_label": [0, 0, 1, 0], "expense_ratio": 0.05, "total_net_assets": [10.0, 5.0, 1.0, 1.0]})
    out = mark_duplicates(u, prices, overrides_file=tmp_path / "none.csv").set_index("ticker")
    assert out["duplicate_of"].to_dict() == {"NEW": "OLD", "OLD": "", "ESGV": "", "OTHER": ""}
    assert out.loc["OLD", "ref_weight"] == 15.0  # the kept fund stands for the whole group


def test_duplicate_override_adds_and_removes(tmp_path):
    rng = np.random.default_rng(1)
    prices = pd.DataFrame((1 + rng.normal(0, 0.01, (len(DATES), 2))).cumprod(axis=0), index=DATES, columns=["A", "B"])
    u = pd.DataFrame({"ticker": ["A", "B"], "category": "cash_like", "esg_label": 0,
                      "expense_ratio": 0.1, "total_net_assets": 1.0})
    ov = tmp_path / "ov.csv"
    ov.write_text("ticker,field,value,reason\nB,duplicate_of,A,same T-bills\n")
    assert mark_duplicates(u, prices, ov).set_index("ticker").loc["B", "duplicate_of"] == "A"


def test_small_positions_are_removed_and_rules_still_hold(monkeypatch):
    rng = np.random.default_rng(2)
    n = 30
    tickers = [f"F{i}" for i in range(n)]
    factor = rng.normal(0, 0.01, (len(DATES), 1))
    r = pd.DataFrame(factor * rng.uniform(0.2, 1.2, n) + rng.normal(0, 0.006, (len(DATES), n)), index=DATES, columns=tickers)
    universe = pd.DataFrame({"bucket": ["equity"] * 20 + ["bonds"] * 10, "esg_label": 0}, index=tickers)
    spec = PortfolioSpec(risk_aversion=4, bucket_bounds={"equity": (0, 0.6)}, max_weight=0.25)
    monkeypatch.setattr(portfolio, "MIN_POSITION", 0.0)
    loose = build_portfolio(r, universe, spec).weights
    monkeypatch.setattr(portfolio, "MIN_POSITION", 0.03)
    tight = build_portfolio(r, universe, spec).weights
    assert len(tight) < len(loose) and tight.min() >= 0.03 - 1e-6
    assert abs(tight.sum() - 1) < 1e-8 and tight.max() <= 0.25 + 1e-6
    assert tight[universe.loc[tight.index, "bucket"] == "equity"].sum() <= 0.6 + 1e-6


def test_crisis_stats_on_a_known_path():
    r = pd.Series([0.0, -0.1, -0.1, 0.05, 0.3, 0.0], index=pd.bdate_range("2020-01-01", periods=6))
    s = crisis_stats(r, "2020-01-01", "2020-01-03")  # measured from the close of Jan 1: falls 10% twice
    assert s["Crisis return"] == pytest.approx(0.81 - 1)
    assert s["Max drawdown in crisis"] == pytest.approx(0.81 - 1)
    assert s["Days to recover"] == 4  # 0.81 * 1.05 * 1.3 = 1.1056 >= 1 on the 4th trading day


def test_buy_and_hold_drifts_with_the_market():
    r = pd.DataFrame({"A": [0.1, 0.1], "B": [0.0, 0.0]}, index=pd.bdate_range("2020-01-01", periods=2))
    bh = buy_and_hold(r, pd.Series({"A": 0.5, "B": 0.5}), "2020-01-01", "2020-01-02")
    assert (1 + bh).prod() == pytest.approx(0.5 * 1.21 + 0.5)


def test_run_and_summarize_backtests():
    rng = np.random.default_rng(3)
    r = pd.DataFrame(rng.normal(3e-4, 0.01, (900, 3)), index=pd.bdate_range("2019-01-01", periods=900), columns=list("ABC"))
    results = run_backtests(r, {"EW": equal_weight, "EW again": equal_weight}, lookback=200, rebalance_every=21)
    single = walk_forward(r, equal_weight, lookback=200, rebalance_every=21)[0]
    assert np.allclose(results["EW"].returns, single)  # parallel run gives the same answer
    table = summary_table(results)
    assert list(table.index) == ["EW", "EW again"] and table.loc["EW", "Funds held (avg)"] == 3
    crises = {"test": ("2020-03-02", "2020-03-20")}
    assert len(crisis_table(results, crises)) == 2
    assert len(rebalancing_table(results, r, crises)) == 2
