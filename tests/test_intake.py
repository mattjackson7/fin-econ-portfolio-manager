import pytest

from models.clients import EXAMPLE_INDIVIDUALS
from models.intake import (
    FIELDS, is_complete, json_schema, missing, new_intake, set_values, summary, to_profile,
)
from models import intake as model
from models.spec import profile_to_spec
from models.universe import load_universe

UNIVERSE = load_universe()

YOUNG_PROFESSIONAL = {
    "age": 25, "investable_assets": 60_000, "annual_savings": 15_000, "savings_until_age": 60,
    "goals": [
        {"name": "House down payment", "amount": 80_000, "start_age": 30},
        {"name": "Retirement income", "amount": 4_000, "start_age": 60, "end_age": 90, "per_year": 12},
        {"name": "Inheritance for children", "amount": 250_000, "start_age": 90, "essential": False},
    ],
    "max_loss": 0.20, "certainty_equivalent": 0.03,
}


def test_empty_intake_asks_most_important_first():
    order = [f.name for f in missing(new_intake("individual"))]
    assert order[:3] == ["age", "investable_assets", "goals"]
    assert order[3:5] == ["max_loss", "target_return"]  # two kinds of risk evidence (any kinds count)
    assert not is_complete(new_intake("individual"))


def test_valid_values_are_kept_even_when_others_fail():
    intake = new_intake("individual")
    errors = set_values(intake, {
        "age": 30,
        "investable_assets": -5,  # negative
        "goals": [{"name": "Car", "amount": 20_000, "start_age": 25}],  # before current age
        "excluded_categories": ["tobacco"],  # not a category
        "favourite_colour": "blue",  # not a variable
    })
    assert intake["age"] == 30
    assert len(errors) == 4 and all(intake[k] is None for k in ("investable_assets", "goals", "excluded_categories"))


def test_only_age_and_amount_are_required_and_the_rest_defaults():
    intake = new_intake("individual")
    assert [f.name for f in missing(intake, include_optional=False)] == ["age", "investable_assets"]
    set_values(intake, {"age": 40, "investable_assets": 100_000, "annual_savings": 10_000})
    assert is_complete(intake)
    p = to_profile(intake, UNIVERSE)
    assert p.risk_tolerance == model.DEFAULT_TOLERANCE and p.goals == [] and p.horizon_years == 25
    assert p.savings_until_age == 65  # savings run to retirement, not stopping today
    set_values(intake, {"goals": [{"name": "Income", "amount": 3000, "start_age": 60, "end_age": 90, "per_year": 12}]})
    assert to_profile(intake, UNIVERSE).savings_until_age == 60  # ... or to when the income starts


def test_complete_intake_matches_hand_written_profile():
    intake = new_intake("individual")
    assert set_values(intake, YOUNG_PROFESSIONAL) == []
    assert is_complete(intake)
    p = to_profile(intake, UNIVERSE, name="Young professional")
    expected = EXAMPLE_INDIVIDUALS[0]
    assert (p.age, p.wealth, p.annual_savings, p.savings_until_age) == (
        expected.age, expected.wealth, expected.annual_savings, expected.savings_until_age)
    assert [(g.name, g.amount, g.start, g.end, g.payments_per_year, g.essential) for g in p.goals] == [
        (g.name, g.amount, g.start, g.end, g.payments_per_year, g.essential) for g in expected.goals]
    assert profile_to_spec(p).bucket_bounds  # flows through to the optimizer inputs
    assert any("risk tolerance" in line for line in summary(intake))


def test_preferences_become_constraints():
    intake = new_intake("individual")
    set_values(intake, {**YOUNG_PROFESSIONAL, "esg_preference": "require", "emergency_fund": 10_000,
                        "excluded_categories": ["emerging_equity", "gold"]})
    p = to_profile(intake, UNIVERSE)
    assert p.min_esg_score == 80
    assert p.excluded_tickers == set(UNIVERSE.index[UNIVERSE["category"].isin(["emerging_equity", "gold"])])
    assert {"EEM", "VWO", "GLD"} <= p.excluded_tickers
    # money needed at short notice is a reserve held in bonds, not spending: never a goal (Bug 1: counted twice)
    assert p.short_notice_reserve == 10_000 and not any("reserve" in g.name.lower() for g in p.goals)
    spec = profile_to_spec(p)
    assert spec.bucket_bounds["bonds"][0] == pytest.approx(10_000 / YOUNG_PROFESSIONAL["investable_assets"])


def test_incomplete_intake_cannot_build_a_profile():
    intake = new_intake("individual")
    set_values(intake, {"age": 40})
    with pytest.raises(ValueError, match="investable_assets"):
        to_profile(intake, UNIVERSE)


def test_institution_needs_liabilities_or_spending_depending_on_kind():
    pension = new_intake("institution")
    set_values(pension, {"institution_kind": "pension", "assets": 5e8, "committee_risk": "medium"})
    assert [f.name for f in missing(pension, include_optional=False)] == ["liabilities"]
    set_values(pension, {"liabilities": [{"name": "Benefits", "amount": 3e7, "start_age": 1, "end_age": 30}]})
    assert profile_to_spec(to_profile(pension, UNIVERSE)).liability_hedge

    endow = new_intake("institution")
    set_values(endow, {"institution_kind": "endowment", "assets": 1e9, "committee_risk": "high",
                       "policy_ranges": {"real_assets": [0.05, 0.2]}})
    assert [f.name for f in missing(endow, include_optional=False)] == ["spending_rate"]
    set_values(endow, {"spending_rate": 0.045})
    assert to_profile(endow, UNIVERSE).policy_ranges == {"real_assets": (0.05, 0.2)}


def test_json_schema_lists_every_variable():
    for kind in ("individual", "institution"):
        schema = json_schema(kind)
        assert set(schema["properties"]) == {f.name for f in FIELDS if kind in f.for_types}
    props = json_schema("individual")["properties"]
    assert props["max_loss"]["type"] == "number" and props["max_loss"]["maximum"] == 0.8


def test_monthly_goal_without_an_end_age_runs_to_90():
    intake = new_intake("individual")
    errors = set_values(intake, {"age": 31, "goals": [{"name": "Retirement income", "amount": 5000, "start_age": 60,
                                                        "per_year": 12}]})
    assert errors == [] and intake["goals"][0]["end_age"] == 90


def test_questions_for_portfolio_never_waits_on_detail():
    intake = model.new_intake("individual")
    assert [f.name for f in model.questions_for_portfolio(intake)] == ["age", "investable_assets"]
    # Risk answers that disagree, no goals, savings with no stop age: still enough for a portfolio.
    assert model.set_values(intake, {"age": 40, "investable_assets": 200_000, "annual_savings": 5_000,
                                     "max_loss": 0.05, "stock_share": 0.95}) == []
    assert model.is_complete(intake) and model.questions_for_portfolio(intake) == []
    assert model.to_profile(intake, UNIVERSE).risk_tolerance is not None
