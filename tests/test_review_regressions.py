"""Regression tests for the six issues a classmate's code review found (Dec 2026), one test or more per issue,
each with the review's own example client. Run: python3 -m pytest tests/test_review_regressions.py"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from models import personal, risk, whatif  # noqa: E402
from models.estimation import daily_returns  # noqa: E402
from models.intake import new_intake, set_values, to_profile  # noqa: E402
from models.macro import (  # noqa: E402
    RATE_PASS_THROUGH_10Y, curve_response, duration_betas, estimate_sensitivities, fed_scenario, load_durations,
    load_macro, market_betas, scenario_betas,
)
from models.portfolio import BUCKET_WORDS, build_portfolio, mix_words, whole_percents  # noqa: E402
from models.spec import horizon_capacity, profile_to_spec  # noqa: E402
from models.universe import PRICES_FILE, load_universe  # noqa: E402

pytestmark = pytest.mark.skipif(not PRICES_FILE.exists(), reason="no price data")

UNIVERSE = load_universe()
PRICES = pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)
WINDOW = daily_returns(PRICES).iloc[-504:]
RF = 0.04

# The review's example clients (risk answers recorded the way the assistant is now told to record them).
SHORT_NOTICE = {"age": 58, "investable_assets": 100_000, "annual_savings": 0, "emergency_fund": 40_000,
                "short_term_withdrawals": True, "short_term_amount": 85_000,
                "goals": [{"name": "Lump sum", "amount": 85_000, "start_age": 59, "essential": True}],
                "max_loss": 0.15, "stock_share": 0.5}
SURE_THING = {"age": 35, "investable_assets": 150_000, "annual_savings": 8_000, "savings_until_age": 55,
              "goals": [{"name": "Lump sum", "amount": 400_000, "start_age": 55, "essential": True}],
              "max_loss": 0.45, "bet_preference": "always_sure", "stock_share": 0.5}
RETIREE = {"age": 67, "investable_assets": 800_000, "annual_savings": 0,
           "goals": [{"name": "Retirement income", "amount": 45_000, "start_age": 67, "end_age": 82, "per_year": 1}],
           "max_loss": 0.10, "bet_preference": "always_sure", "self_rating": 2, "stock_share": 0.2,
           "dependents": 2, "dependent_support": 30_000, "dependent_support_years": 10,
           "short_term_withdrawals": True, "short_term_amount": 90_000, "account_type": "rrsp"}
YOUNG_SAVER = {"age": 22, "investable_assets": 50_000, "annual_savings": 15_000, "savings_until_age": 62,
               "goals": [{"name": "Two million", "amount": 2_000_000, "start_age": 62, "essential": True}],
               "max_loss": 0.5, "self_rating": 10, "stock_share": 1.0}


def intake_for(answers: dict) -> dict:
    intake = new_intake("individual")
    assert set_values(intake, answers) == []
    return intake


def build(answers: dict):
    spec = profile_to_spec(to_profile(intake_for(answers), UNIVERSE))
    return spec, build_portfolio(WINDOW, UNIVERSE, spec)


def mix(weights) -> pd.Series:
    return weights.groupby(UNIVERSE.loc[weights.index, "bucket"]).sum()


# ---- 4: one portfolio and one set of goal chances everywhere ----
def test_4_every_view_shows_the_same_portfolio_and_goal_chances():
    from services import model_source as ms
    from services import scenarios

    intake = intake_for(RETIREE)
    key = json.dumps(intake, sort_keys=True, default=str)
    f = ms._client(key, RF)
    shown = dict(f.goals)  # get_portfolio and My Profile
    o = ms._scenario(key, RF, "rates_up_3", "{}", True, "optimized")
    assert {g.name: g.before for g in o.goals} == shown  # Scenarios tab, before the shock
    assert {x.ticker for x in o.funds} == set(f.target.index)  # the same funds, not the drifted account
    window = ms._market()["returns"].iloc[-ms.WINDOW:]
    plan = whatif.run(intake, ms._market()["universe"], window, RF)["current_plan"]["goal_probabilities"]
    assert plan == {n: round(p, 3) for n, p in shown.items()}  # the what-if baseline
    assert scenarios.DEFAULT["portfolio"] == "optimized" and scenarios.clean({})["portfolio"] == "optimized"
    again = ms._scenario.__wrapped__(key, RF, "rates_up_3", "{}", True, "optimized")  # uncached: same seed
    assert [g.before for g in again.goals] == [g.before for g in o.goals]
    assert not any(n == personal.SHORT_TERM_GOAL for n in shown)  # the $90,000 overlaps the goals due then


# ---- 1: money needed soon is counted once ----
def test_1_short_notice_cash_withdrawals_and_a_one_year_goal_are_one_need():
    p = to_profile(intake_for(SHORT_NOTICE), UNIVERSE)
    assert [g.name for g in p.goals] == ["Lump sum"]  # no extra withdrawals goal, no reserve goal
    spec, result = build(SHORT_NOTICE)
    assert spec.stats["funded_ratio"] == pytest.approx(100_000 / (85_000 / 1.03), rel=1e-6)  # 117.6% x 1.03
    assert spec.stats["funded_ratio"] > 1.17
    assert spec.bucket_bounds["bonds"][0] == personal.MAX_SHORT_TERM_FLOOR  # the cash need sits in bonds
    steps = {s["key"]: s for s in spec.trace}
    assert "counted once" in steps["near_term"]["detail"] and "reserve" in steps["near_term"]["detail"]
    sim = whatif.outcomes(p, whatif.build_plan(intake_for(SHORT_NOTICE), UNIVERSE, WINDOW, RF))
    assert sim["goal_probabilities"]["Lump sum"] > 0.95


# ---- 6: an underfunded goal 40 years away does not force bonds ----
def test_6_a_distant_underfunded_goal_does_not_force_bonds():
    spec, result = build(YOUNG_SAVER)
    assert spec.stats["funded_ratio"] < 0.8 and spec.stats["capacity_from_funding"] < 5
    assert spec.stats["capacity"] == pytest.approx(10.0) and mix(result.weights)["equity"] > 0.8
    capacity = next(s for s in spec.trace if s["key"] == "capacity")["detail"]
    assert "would not raise the chance" in capacity and "it would lower it" in capacity
    # the limit fades with time: in full for money due now, not at all 30+ years away
    assert horizon_capacity(4.0, 1.0) == pytest.approx(4.0) and horizon_capacity(4.0, 0.0) == pytest.approx(10.0)
    sooner = dict(YOUNG_SAVER, goals=[{"name": "Soon", "amount": 200_000, "start_age": 24, "essential": True}],
                  annual_savings=0)
    assert build(sooner)[0].stats["capacity"] < 6  # the same shortfall two years out still lowers capacity


# ---- 5: interest-rate scenarios move bond funds by duration ----
@pytest.fixture(scope="module")
def betas():
    return scenario_betas(estimate_sensitivities(PRICES, load_macro()), UNIVERSE, market_betas(PRICES))


def test_5_bond_funds_move_by_duration(betas):
    shock = fed_scenario(policy_rate=3.0)
    move = {t: float(betas.loc[t] @ shock) for t in ["SHV", "SHY", "IGSB", "HYG", "JNK", "MUB", "VTEB", "AGG", "TLT"]}
    assert move["MUB"] == pytest.approx(move["VTEB"]) and move["HYG"] < -0.03  # look-alikes agree; no 0.0%
    assert move["SHV"] > move["SHY"] > move["IGSB"] > move["HYG"] > move["AGG"] > move["TLT"]  # longer loses more
    durations = load_durations()
    assert durations["MUB"] == durations["VTEB"] and durations["HYG"] > durations["IGSB"] > durations["SHY"]
    for d in (0.5, 2, 6, 16):
        policy, ten = duration_betas(d)  # partial effects: the policy one holds the 10-year yield fixed
        assert ten <= 0 and policy + RATE_PASS_THROUGH_10Y * ten < 0  # a rate rise never lifts a bond fund
        assert policy + RATE_PASS_THROUGH_10Y * ten == pytest.approx(-d * curve_response(d) / 100)


def test_5_look_alike_funds_are_used_once_and_munis_stay_out_of_sheltered_accounts():
    assert UNIVERSE.loc["VTEB", "duplicate_of"] == "MUB" and UNIVERSE.loc["IAGG", "duplicate_of"] == "BNDX"
    assert UNIVERSE.loc["JNK", "duplicate_of"] == "HYG"
    spec, result = build(RETIREE)
    held = set(result.weights.index)
    assert not held & {"MUB", "VTEB", "JNK", "IAGG"}
    assert {"MUB", "VTEB"} <= spec.excluded_tickers


# ---- 2: "I'd take the sure 2% every time" is a cautious answer ----
def test_2_preferring_the_sure_thing_reads_as_cautious():
    assert risk.to_tolerance(risk.from_bet_preference("always_sure")) == pytest.approx(2.5)
    assert risk.to_tolerance(risk.from_certainty_equivalent(0.02)) > 7  # why recording 0.02 read them as bold
    order = [risk.from_bet_preference(k) for k in risk.BET_PREFERENCES]
    assert order == sorted(order, reverse=True)  # more willing to bet = lower risk aversion
    assert set_values(new_intake("individual"), {"bet_preference": "sometimes"})  # only the listed answers
    assert "bet_preference" in risk.describe(new_intake("individual"))["any_of_these_kinds_counts"]
    spec, result = build(SURE_THING)
    equity = mix(result.weights)["equity"]
    assert 0.40 <= equity <= 0.55  # near the ~50% they asked for, not the 73% horizon limit
    assert not any("maximum" in line for line in result.explanation)
    willingness = next(s for s in spec.trace if s["key"] == "willingness")["detail"]
    assert "not a limit" in willingness  # the 50% is evidence, never called a cap


def test_2_savings_are_in_the_simulation_and_goals_are_in_todays_dollars():
    p = to_profile(intake_for(SURE_THING), UNIVERSE)
    plan = whatif.build_plan(intake_for(SURE_THING), UNIVERSE, WINDOW, RF)
    with_savings = whatif.outcomes(p, plan)["goal_probabilities"]["Lump sum"]
    plan.profile.annual_savings = 0.0
    without = whatif.outcomes(plan.profile, plan)["goal_probabilities"]["Lump sum"]
    assert with_savings > without
    from models.projection import nominal_amount
    assert nominal_amount(400_000, 20) == pytest.approx(400_000 * 1.02 ** 20)


# ---- 3: reported weights come from the optimizer and add up to 100 ----
def test_3_whole_percents_always_add_up_to_100():
    rng = np.random.default_rng(0)
    for _ in range(500):
        w = rng.dirichlet(np.ones(rng.integers(2, 18)))
        pct = whole_percents(dict(enumerate(w)))
        assert sum(pct.values()) == 100 and all(abs(pct[i] - 100 * w[i]) < 1 for i in pct)
    assert whole_percents({"a": 1 / 3, "b": 1 / 3, "c": 1 / 3}) == {"a": 34, "b": 33, "c": 33}
    # plain rounding would show 33% + 33% + 33% = 99%
    assert mix_words({"equity": 0.334, "bonds": 0.333, "real_assets": 0.333}) == "34% stocks · 33% bonds · 33% real assets"
    assert mix_words({"equity": 0.296, "bonds": 0.704}) == "30% stocks · 70% bonds"


def test_3_the_cautious_retiree_gets_a_cautious_mix_reported_consistently():
    spec, result = build(RETIREE)
    m = mix(result.weights)
    assert m["equity"] <= 0.25  # 10% max loss, the sure thing, 2/10, ~20% stocks
    words = next(s for s in result.trace if s["key"] == "optimizer")["value"]
    assert words == mix_words(m)
    shown = sum(int(part.split("%")[0]) for part in words.split(" · "))
    assert shown == 100
    assert not any("tax" in line.lower() and "municipal" not in line.lower() for line in result.explanation)
    assert all(w >= 0.02 - 1e-9 for w in result.weights)  # no 0.2% leftovers (and no "0% real assets")
    assert {b for b, _ in BUCKET_WORDS} >= set(m.index)
