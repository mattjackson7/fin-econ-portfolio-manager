"""Tests for the macro sensitivities that link to the Fed project."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.macro import (
    MACRO_FILE, STOCK_RESPONSE_PER_POINT, estimate_sensitivities, fed_scenario, load_macro,
    market_betas, quarterly_returns, scenario_betas, scenario_impact,
)

QUARTERS = pd.date_range("2005-03-31", periods=60, freq="QE")


def fake_world(seed=0):
    """Quarterly macro levels and daily prices for a bond fund with duration 7 and a fund
    unrelated to macro."""
    rng = np.random.default_rng(seed)
    macro = pd.DataFrame({
        "policy_rate": 2 + rng.normal(0, 0.5, len(QUARTERS)).cumsum() * 0.2,
        "yield_10y": 3 + rng.normal(0, 0.4, len(QUARTERS)).cumsum() * 0.3,
        "inflation": 2 + rng.normal(0, 0.3, len(QUARTERS)),
        "unemployment": 5 + rng.normal(0, 0.3, len(QUARTERS)),
    }, index=QUARTERS)
    dy = macro["yield_10y"].diff().fillna(0)
    q_ret = pd.DataFrame({"BOND": -0.07 * dy + rng.normal(0, 0.002, len(QUARTERS)),
                          "NOISE": rng.normal(0.01, 0.05, len(QUARTERS))}, index=QUARTERS)
    days = pd.bdate_range(QUARTERS[0] - pd.Timedelta(days=80), QUARTERS[-1])
    q_prices = (1 + q_ret).cumprod()
    prices = q_prices.reindex(days, method="bfill").ffill()  # flat within each quarter, ends on the quarter value
    return macro, prices


def test_partial_first_quarter_is_left_out():
    days = pd.bdate_range("2020-02-10", "2020-12-31")
    prices = pd.DataFrame({"A": np.linspace(100, 120, len(days))}, index=days)
    r = quarterly_returns(prices)
    assert r.index[0] == pd.Timestamp("2020-06-30") and r["A"].notna().all()


def test_recovers_known_duration_and_flags_noise():
    macro, prices = fake_world()
    s = estimate_sensitivities(prices, macro)
    assert s.betas.loc["BOND", "yield_10y"] == pytest.approx(-0.07, abs=0.005)
    assert s.stats.loc["BOND", "r_squared"] > 0.9
    assert (s.t_stats.loc["NOISE"].abs() < 3).all()


def test_fed_scenario_uses_fed_project_pass_through():
    shock = fed_scenario(policy_rate=2.0, qe_pct_gdp=10.0)
    assert shock["yield_10y"] == pytest.approx(0.32 * 2 - 0.034 * 10)
    assert fed_scenario(policy_rate=1.0, yield_10y=0.5)["yield_10y"] == 0.5


def test_scenario_channels_and_portfolio_impact():
    macro, prices = fake_world()
    sens = estimate_sensitivities(prices, macro)
    universe = pd.DataFrame({"bucket": ["bonds", "equity"]}, index=["BOND", "NOISE"])
    betas = scenario_betas(sens, universe, pd.Series({"BOND": 0.1, "NOISE": 1.5}))
    assert betas.loc["BOND", "yield_10y"] == pytest.approx(-0.07, abs=0.005)  # bonds: regression
    assert betas.loc["NOISE", "policy_rate"] == pytest.approx(1.5 * STOCK_RESPONSE_PER_POINT)  # stocks: event study
    assert betas.loc["NOISE", "yield_10y"] == 0  # unreliable or not this fund's channel
    w = pd.Series({"BOND": 0.5, "NOISE": 0.5})
    shock = fed_scenario(policy_rate=1.0)
    out = scenario_impact(betas, w, shock)
    expected = 0.5 * betas.loc["BOND"] @ shock + 0.5 * betas.loc["NOISE"] @ shock
    assert out["portfolio"] == pytest.approx(expected)
    assert out["explanation"][0].startswith("Estimated immediate effect")


def test_market_beta_of_market_is_one():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2019-01-01", periods=1500)
    m = rng.normal(0, 0.01, len(days))
    prices = pd.DataFrame({"SPY": (1 + m).cumprod(), "LEV": (1 + 2 * m).cumprod()}, index=days)
    b = market_betas(prices)
    assert b["SPY"] == pytest.approx(1) and b["LEV"] == pytest.approx(2, abs=0.05)


PRICES = Path(MACRO_FILE).with_name("prices.csv")


@pytest.mark.skipif(not (PRICES.exists() and Path(MACRO_FILE).exists()), reason="no data files")
def test_real_bond_sensitivities_match_durations():
    s = estimate_sensitivities(pd.read_csv(PRICES, index_col=0, parse_dates=True), load_macro())
    assert -20 < 100 * s.betas.loc["TLT", "yield_10y"] < -12  # 20+ year Treasuries, duration ~17
    assert -9 < 100 * s.betas.loc["IEF", "yield_10y"] < -6  # 7-10 year Treasuries, duration ~7.5
