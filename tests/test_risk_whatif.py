"""Tests for the continuous risk measures and the what-if solvers."""
import pytest

from models import risk
from models.clients import EXAMPLE_INDIVIDUALS
from models.goals import Goal
from models.intake import is_complete, missing, new_intake, set_values, to_profile
from models.spec import tolerance_to_risk_aversion
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from models import whatif


def test_formulas_match_their_definitions():
    # 20% bad-year loss -> volatility 0.20 / 1.645 -> lambda = Sharpe / volatility
    assert risk.from_max_loss(0.20) == pytest.approx(risk.MARKET_SHARPE * 1.645 / 0.20)
    # bet +30% / -15%: expected gain 7.5%, variance 0.225^2; certain 0 -> lambda = 2 x 0.075 / 0.050625
    assert risk.from_certainty_equivalent(0.0) == pytest.approx(2 * 0.075 / 0.225 ** 2)
    assert risk.from_max_loss(0.10) > risk.from_max_loss(0.30)  # less loss accepted = more risk-averse
    assert risk.from_certainty_equivalent(0.06) < risk.from_certainty_equivalent(0.0)


def test_tolerance_scale_round_trips():
    for tol in (2.0, 5.5, 8.0):
        assert risk.to_tolerance(tolerance_to_risk_aversion(tol)) == pytest.approx(tol)


def test_new_kinds_follow_their_formulas():
    sharpe = risk.MARKET_SHARPE
    assert risk.from_target_return(0.08) == pytest.approx(sharpe ** 2 / (0.08 - risk.CASH_RATE))
    assert risk.from_target_return(0.02) == risk.LAMBDA_RANGE[1]  # no more than cash: almost no risk
    assert risk.from_stock_share(0.7) == pytest.approx(sharpe / (0.7 * risk.STOCK_VOLATILITY))
    assert risk.from_target_volatility(0.12) == pytest.approx(sharpe / 0.12)
    assert risk.to_tolerance(risk.from_self_rating(7)) == pytest.approx(7)
    # hoping for more return, or more stocks, means more risk tolerance
    assert risk.from_target_return(0.10) < risk.from_target_return(0.06)
    assert risk.from_stock_share(0.9) < risk.from_stock_share(0.4)


def test_any_two_agreeing_kinds_settle_it_and_disagreement_needs_one_more():
    intake = new_intake("individual")
    set_values(intake, {"investable_assets": 100_000})
    assert risk.still_needed(intake) == 2 and len(risk.needed(intake)) == 2
    set_values(intake, {"target_return": 0.075, "stock_share": 0.75})  # tolerances ~6.4 and ~6.5
    assert risk.settled(intake) and risk.needed(intake) == []
    set_values(intake, {"stock_share": 0.2})  # now much more cautious than the return hoped for
    assert not risk.settled(intake) and risk.still_needed(intake) == 1
    assert risk.describe(intake)["answers_disagree"]
    set_values(intake, {"self_rating": 5})
    assert risk.settled(intake)
    lams = risk.measures(intake).values()
    assert min(lams) < risk.risk_aversion(intake) < max(lams)  # the geometric mean sits between


def test_volunteered_answer_counts_and_unneeded_questions_are_not_asked():
    intake = new_intake("individual")
    set_values(intake, {"age": 40, "investable_assets": 200_000, "max_loss": 0.15, "certainty_equivalent": 0.02,
                        "goals": [{"name": "Retire", "amount": 4000, "start_age": 65, "end_age": 90, "per_year": 12}]})
    names = [f.name for f in missing(intake, include_optional=False)]
    assert not set(names) & set(risk.MEASURES) and is_complete(intake)  # risk answers never hold up a portfolio


def test_profile_uses_measured_tolerance():
    intake = new_intake("individual")
    set_values(intake, {"age": 30, "investable_assets": 50_000, "max_loss": 0.30, "certainty_equivalent": 0.05,
                        "goals": [{"name": "Car", "amount": 20_000, "start_age": 33}]})
    assert to_profile(intake, universe=__import__("pandas").DataFrame({"category": []})).risk_tolerance == \
        pytest.approx(risk.tolerance(intake))


P = EXAMPLE_INDIVIDUALS[0]  # 25, $60k saved, $15k a year until 60
PLAN = whatif.Plan(profile=P, spec=SimpleNamespace(stats={}), weights=pd.Series({"SPY": 1.0}),
                   expected_return=0.045, volatility=0.15, mix={"equity": 1.0})


def test_youngest_age_is_later_for_bigger_purchases():
    def youngest(amount):
        prof = replace(P, goals=P.goals + [Goal("Down payment", amount, start=40)])
        return whatif.solve(prof, PLAN, "goal_start_age", "Down payment", goal="Down payment")
    small, big = youngest(50_000), youngest(150_000)
    assert small["meaning"] == "smallest value that works" and small["value"] < big["value"]
    assert big["probability_reached"] >= 0.8
    # affordable for a range of ages, but not after retirement withdrawals start draining the savings
    assert big["works_for"][0][0] == big["value"] and big["works_for"][-1][1] < whatif.MAX_AGE


def test_largest_income_and_earliest_retirement():
    income = whatif.solve(P, PLAN, "goal_amount", "Retirement income", goal="retirement INCOME")
    assert income["meaning"] == "largest value that works" and income["value"] > 0
    assert income["probability_reached"] == pytest.approx(0.8, abs=0.02)
    early = whatif.solve(P, PLAN, "retirement_age", "Retirement income")
    assert P.age < early["value"] <= whatif.MAX_AGE


def test_savings_needed_rises_with_the_goal_and_unreachable_is_reported():
    def needed(amount):
        prof = replace(P, goals=[Goal("Retirement income", amount, start=60, end=90, payments_per_year=12)])
        return whatif.solve(prof, PLAN, "annual_savings", "Retirement income")
    assert needed(8000)["value"] > needed(4000)["value"]
    impossible = whatif.solve(replace(P, goals=[Goal("Yacht", 1e10, start=30)]), PLAN, "annual_savings", "Yacht")
    assert impossible["reachable"] is False and "note" in impossible


def test_changes_are_applied_to_a_copy_and_validated():
    intake = new_intake("individual")
    set_values(intake, {"age": 30, "goals": [{"name": "Retire", "amount": 4000, "start_age": 65, "end_age": 90, "per_year": 12}]})
    new, errors = whatif.apply_changes(intake, {"annual_savings": 10_000, "update_goals": {"retire": {"amount": 5000}},
                                                "add_goals": [{"name": "Car", "amount": 30_000, "start_age": 35}],
                                                "first_year_return": -0.3})
    assert errors == [] and intake["goals"][0]["amount"] == 4000  # original untouched
    assert new["annual_savings"] == 10_000 and [g["amount"] for g in new["goals"]] == [5000, 30_000]
    _, errors = whatif.apply_changes(intake, {"age": 5, "update_goals": {"nope": {"amount": 1}}})
    assert len(errors) == 2


def test_life_events_lower_the_odds():
    calm = whatif.outcomes(P, PLAN)["goal_probabilities"]["Retirement income"]
    crash_now = whatif.Scenario([], [], first_year_return=-0.4)
    crash_at_40 = whatif.Scenario([], [(40, -0.4)])
    year_off = whatif.Scenario([(35, 37)], [])
    for scenario in (crash_now, crash_at_40, year_off):
        assert whatif.outcomes(P, PLAN, scenario)["goal_probabilities"]["Retirement income"] < calm
    s = whatif.Scenario.from_changes({"pause_savings": [{"from_age": 35}], "market_shocks": [{"age": 36, "return": -0.3}]})
    assert s.pauses == [(35, 35)] and s.shocks == [(36, -0.3)]


def test_answers_are_spelled_out():
    sol = whatif.solve(P, PLAN, "goal_amount", "Retirement income", goal="Retirement income")
    sentence = whatif.answer_sentence(sol, 0.8)
    assert sentence.startswith("The largest amount for 'Retirement income'") and "$" in sentence
    sol = whatif.solve(replace(P, goals=[Goal("Yacht", 1e10, start=30)]), PLAN, "annual_savings", "Yacht")
    assert whatif.answer_sentence(sol, 0.8).startswith("No yearly savings")


PRICES = Path(__file__).resolve().parents[1] / "data" / "prices.csv"


@pytest.mark.skipif(not PRICES.exists(), reason="no price data")
def test_run_on_real_data():
    from models.estimation import daily_returns
    from models.universe import load_universe
    universe = load_universe()
    window = daily_returns(pd.read_csv(PRICES, index_col=0, parse_dates=True)).iloc[-504:]
    intake = new_intake("individual")
    set_values(intake, {"age": 29, "investable_assets": 85_000, "annual_savings": 18_000, "savings_until_age": 65,
                        "goals": [{"name": "Retirement income", "amount": 4500, "start_age": 65, "end_age": 90, "per_year": 12}],
                        "max_loss": 0.2, "certainty_equivalent": 0.03})
    out = whatif.run(intake, universe, window, 0.035, changes={"risk_tolerance": 9},
                     solve_for={"variable": "goal_amount", "goal": "Retirement income"})
    # more risk tolerance alone means more stocks (with a goal solved for, the plan is rebuilt at the bigger goal,
    # which lowers capacity, so compare without solving)
    bolder = whatif.run(intake, universe, window, 0.035, changes={"risk_tolerance": 9})
    assert bolder["changed_plan"]["portfolio_mix"].get("equity", 0) > bolder["current_plan"]["portfolio_mix"].get("equity", 0)
    assert out["solution"]["reachable"] and out["solution"]["value"] > 0 and out["solution"]["answer"]
    assert "->" in out["comparison"]
    assert "error" in whatif.run(new_intake("individual"), universe, window, 0.035)
    # a placeholder age for a new goal must not decide the answer: the plan is rebuilt at the answer
    ask = {"variable": "goal_start_age", "goal": "Down payment", "target": "Down payment"}
    early = whatif.run(intake, universe, window, 0.035, solve_for=ask,
                       changes={"add_goals": [{"name": "Down payment", "amount": 250_000, "start_age": 30}]})
    late = whatif.run(intake, universe, window, 0.035, solve_for=ask,
                      changes={"add_goals": [{"name": "Down payment", "amount": 250_000, "start_age": 60}]})
    assert abs(early["solution"]["value"] - late["solution"]["value"]) <= 1
