"""VaR and expected shortfall: checked against closed-form values and a hand-worked sample."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from models.risk_measures import TRADING_DAYS, historical, horizon_returns, parametric, portfolio_returns


def test_parametric_matches_the_normal_formulas():
    cov = pd.DataFrame([[0.04]], index=["A"], columns=["A"])  # 20% annual volatility
    w = pd.Series({"A": 1.0})
    t = parametric(w, pd.Series({"A": 0.0}), cov, confidence=0.95, horizon_days=1)
    sd = 0.2 / np.sqrt(TRADING_DAYS)
    assert t.var == pytest.approx(1.6448536 * sd, rel=1e-6)
    assert t.es == pytest.approx(sd * norm.pdf(1.6448536) / 0.05, rel=1e-6)  # = 2.0627 sd
    assert t.es == pytest.approx(2.0627128 * sd, rel=1e-5)


def test_parametric_horizon_and_mean():
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=["A", "B"], columns=["A", "B"])
    w = pd.Series({"A": 0.5, "B": 0.5})
    mu = pd.Series({"A": 0.08, "B": 0.04})
    t = parametric(w, mu, cov, confidence=0.99, horizon_days=21)
    sigma = np.sqrt((0.25 * 0.04 + 0.25 * 0.01) * 21 / TRADING_DAYS)
    mean = 0.06 * 21 / TRADING_DAYS
    assert t.var == pytest.approx(norm.ppf(0.99) * sigma - mean)
    assert t.es == pytest.approx(sigma * norm.pdf(norm.ppf(0.99)) / 0.01 - mean)
    assert t.es > t.var


def test_historical_on_a_hand_worked_sample():
    # 100 daily returns: -10%, -9.9%, ... ; with 95% confidence the 5% quantile sits among the worst five
    values = np.linspace(-0.10, 0.098, 100)
    r = pd.DataFrame({"A": values}, index=pd.bdate_range("2020-01-01", periods=100))
    res = historical(pd.Series({"A": 1.0}), r, confidence=0.95)
    q = np.quantile(values, 0.05)
    assert res.var == pytest.approx(-q)
    assert res.es == pytest.approx(-values[values <= q].mean())
    assert res.days == 100 and res.short_history


def test_portfolio_uses_only_days_all_funds_have_and_constant_weights():
    idx = pd.bdate_range("2020-01-01", periods=5)
    r = pd.DataFrame({"A": [0.01, 0.02, -0.01, 0.0, 0.03], "B": [np.nan, 0.0, 0.01, 0.02, -0.01]}, index=idx)
    p = portfolio_returns(pd.Series({"A": 0.75, "B": 0.25}), r)
    assert len(p) == 4 and p.iloc[0] == pytest.approx(0.75 * 0.02)


def test_horizon_returns_compound():
    d = pd.Series([0.1, 0.1, -0.5], index=pd.bdate_range("2020-01-01", periods=3))
    h = horizon_returns(d, 2)
    assert list(h.round(6)) == [pytest.approx(0.21), pytest.approx(1.1 * 0.5 - 1)]
