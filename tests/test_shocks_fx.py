"""Shock scenarios and currency exposure, on synthetic data with known answers."""
import numpy as np
import pandas as pd
import pytest

from models import fx, shocks

DAYS = pd.bdate_range("2019-01-01", "2024-12-31")


def _levels(returns):
    return 100 * (1 + returns).cumprod()


def _market(seed=0):
    """Synthetic daily prices and factor levels where fund FOO = 0.8 x stocks + 0.5 x oil (+ noise)."""
    rng = np.random.default_rng(seed)
    n = len(DAYS)
    eq, oil, usd, btc = (rng.normal(0, s, n) for s in (0.01, 0.02, 0.004, 0.04))
    ief = rng.normal(0, 0.003, n)
    hyg = ief + 0.3 * eq + rng.normal(0, 0.002, n)
    foo = 0.8 * eq + 0.5 * oil + rng.normal(0, 0.002, n)
    foreign = 0.9 * eq + 1.0 * (1 / (1 + usd) - 1) + rng.normal(0, 0.002, n)
    prices = pd.DataFrame({"SPY": _levels(eq), "IEF": _levels(ief), "HYG": _levels(hyg), "FOO": _levels(foo),
                           "AGG": _levels(ief * 0.8), "INTL": _levels(foreign)}, index=DAYS)
    factors = pd.DataFrame({"oil": _levels(oil), "dollar": _levels(usd), "bitcoin": _levels(btc),
                            "hy_spread": np.nan}, index=DAYS)
    return prices, factors


def test_market_betas_recover_known_sensitivities():
    prices, factors = _market()
    mb = shocks.market_betas(prices, factors)
    assert mb.betas.loc["FOO", "equity"] == pytest.approx(0.8, abs=0.08)
    assert mb.betas.loc["FOO", "oil"] == pytest.approx(0.5, abs=0.05)
    assert mb.spread_duration == shocks.DEFAULT_SPREAD_DURATION  # no spread data in this sample


def test_factor_shock_is_linear_and_zero_shock_does_nothing():
    prices, factors = _market()
    mb = shocks.market_betas(prices, factors)
    macro = pd.DataFrame(0.0, index=["FOO"], columns=["policy_rate", "yield_10y", "inflation", "unemployment"])
    w = pd.Series({"FOO": 1.0})
    none = shocks.factor_shock(w, {}, macro, mb)
    small = shocks.factor_shock(w, {"oil": 0.1}, macro, mb, co_move=False)
    big = shocks.factor_shock(w, {"oil": 0.2}, macro, mb, co_move=False)
    assert none.impact == 0
    assert big.impact == pytest.approx(2 * small.impact)
    assert small.impact == pytest.approx(0.1 * mb.betas.loc["FOO", "oil"])
    named = shocks.factor_shock(w, {"oil": 0.1}, macro, mb, name="Oil +10%")
    assert named.name == "Oil +10%"  # the scenario keeps its own name, whatever moved


def test_co_movement_follows_the_factor_regression():
    prices, factors = _market()
    mb = shocks.market_betas(prices, factors)
    moves, implied = shocks.market_moves({"equity": -0.3}, mb, co_move=True)
    cov = mb.factor_cov
    assert moves["credit"] == pytest.approx(-0.3 * cov.loc["credit", "equity"] / cov.loc["equity", "equity"])
    assert "credit" in implied
    fixed, _ = shocks.market_moves({"equity": -0.3}, mb, co_move=False)
    assert fixed.drop("equity").abs().sum() == 0


def test_replay_uses_actual_returns_and_stand_ins():
    idx = pd.bdate_range("2020-02-03", "2020-03-31")
    prices = pd.DataFrame({"OLD": np.linspace(100, 80, len(idx)), "NEW": np.nan}, index=idx)
    universe = pd.DataFrame({"bucket": ["equity", "equity"], "category": ["us_equity", "us_equity"],
                             "ref_weight": [1.0, 1.0]}, index=["OLD", "NEW"])
    crises = {"test": ("2020-02-03", "2020-03-31")}
    r = shocks.replay(pd.Series({"OLD": 0.5, "NEW": 0.5}), "test", prices, universe, crises=crises)
    assert r.by_fund.loc["OLD", "fund_return"] == pytest.approx(-0.2)
    assert r.proxies == {"NEW": "OLD"} and r.impact == pytest.approx(-0.2)


def test_currency_exposure_of_an_unhedged_foreign_fund():
    prices, factors = _market(1)
    b = fx.fund_betas(prices[["SPY", "AGG", "INTL", "FOO"]], factors["dollar"])
    assert b.loc["INTL", "exposure"] == pytest.approx(1.0, abs=0.15)  # holding stocks fixed
    assert abs(b.loc["FOO", "exposure"]) < 0.15  # no currency in it
    universe = pd.DataFrame({"category": ["international_equity", "us_equity"]}, index=["INTL", "FOO"])
    e = fx.exposure(pd.Series({"INTL": 0.4, "FOO": 0.6}), prices, factors["dollar"], universe)
    assert e["currency_exposure"] == pytest.approx(0.4, abs=0.07) and e["foreign_share"] == pytest.approx(0.4)
    assert e["volatility_min_variance"] <= e["volatility"] + 1e-12  # the optimal hedge never adds risk
