"""Optional personal details (models/personal.py): never required, change nothing when left out, and
each one shifts the plan in the intended direction when given."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from models import intake as model  # noqa: E402
from models import personal, whatif  # noqa: E402
from models.estimation import daily_returns  # noqa: E402
from models.portfolio import build_portfolio  # noqa: E402
from models.spec import RELAXED_NOTE, profile_to_spec  # noqa: E402
from models.universe import PRICES_FILE, load_universe  # noqa: E402

UNIVERSE = load_universe()
WINDOW = daily_returns(pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)).iloc[-504:]
BASE = {"age": 35, "investable_assets": 150_000, "annual_savings": 12_000, "savings_until_age": 65,
        "goals": [{"name": "Retirement income", "amount": 5_000, "start_age": 65, "end_age": 90, "per_year": 12}],
        "max_loss": 0.3, "stock_share": 0.85, "self_rating": 8}
NEUTRAL = {"dependents": 0, "dependent_support": 0, "outside_assets": {}, "short_term_withdrawals": False,
           "reinvest_dividends": True}


def intake_with(**extra):
    intake = model.new_intake("individual")
    assert model.set_values(intake, {**BASE, **extra}) == []
    return intake


def spec_for(**extra):
    return profile_to_spec(model.to_profile(intake_with(**extra), UNIVERSE))


def mix(spec):
    w = build_portfolio(WINDOW, UNIVERSE, spec).weights
    return w.groupby(UNIVERSE.loc[w.index, "bucket"]).sum()


# ---- Never required, and no change when left out ----
def test_extras_are_never_required():
    intake = intake_with()
    assert model.is_complete(intake) and model.questions_for_portfolio(intake) == []
    required = {f.name for f in model.missing(model.new_intake("individual"), include_optional=False)}
    assert not required & set(model.OPTIONAL_EXTRAS) and not any(model.FIELD[k].required for k in model.OPTIONAL_EXTRAS)
    assert set(model.optional_extras(intake)) == set(model.OPTIONAL_EXTRAS)


def test_neutral_answers_change_nothing():
    plain, neutral = spec_for(), spec_for(**NEUTRAL)
    assert plain == neutral and plain.fallback is None and neutral.fallback is None
    assert build_portfolio(WINDOW, UNIVERSE, plain).weights.equals(build_portfolio(WINDOW, UNIVERSE, neutral).weights)
    a = whatif.build_plan(intake_with(), UNIVERSE, WINDOW, 0.04)
    b = whatif.build_plan(intake_with(**NEUTRAL), UNIVERSE, WINDOW, 0.04)
    assert (a.expected_return, a.volatility) == (b.expected_return, b.volatility)


def test_an_account_type_adds_a_note_and_leaves_out_munis_where_sheltered():
    plain, tfsa, taxable = spec_for(), spec_for(account_type="tfsa"), spec_for(account_type="taxable")
    assert (plain.risk_aversion, plain.bucket_bounds) == (tfsa.risk_aversion, tfsa.bucket_bounds)
    added = [r for r in tfsa.reasons if r not in plain.reasons]
    assert len(added) == 2 and added[0].startswith("U.S. municipal bonds left out") and added[1].startswith("Account: TFSA.")
    munis = set(UNIVERSE.index[UNIVERSE["category"] == "municipal_bonds"])
    assert munis and tfsa.excluded_tickers - plain.excluded_tickers == munis  # Bug 5: no munis in an RRSP/TFSA/IRA
    assert taxable.excluded_tickers == plain.excluded_tickers  # in a taxable account their tax exemption is worth having
    for kind in personal.TAX_SHELTERED:
        assert munis <= spec_for(account_type=kind).excluded_tickers
    assert not munis & set(build_portfolio(WINDOW, UNIVERSE, spec_for(account_type="rrsp")).weights.index)


# ---- Each extra moves the plan the intended way ----
def test_dependents_and_capacity_lower_the_risk_used():
    assert spec_for(dependents=2).stats["capacity"] < spec_for().stats["capacity"]
    near = spec_for(age=60).stats["tolerance_used"]  # retirement in 5 years and underfunded: capacity decides
    assert spec_for(age=60, dependents=2).stats["tolerance_used"] < near
    base = spec_for().stats["tolerance_used"]
    assert spec_for(risk_capacity="low").stats["tolerance_used"] == personal.RISK_CAPACITY_CAP["low"]
    assert spec_for(risk_capacity="high").stats["tolerance_used"] == base
    supported = model.to_profile(intake_with(dependents=2, dependent_support=10_000), UNIVERSE)
    goal = next(g for g in supported.goals if g.name == "Support for dependents")
    assert goal.end - goal.start == personal.DEFAULT_SUPPORT_YEARS


def test_outside_assets_tilt_the_account():
    assert spec_for(outside_assets={"precious_metals": 100_000}).bucket_bounds["real_assets"][1] < 0.15
    assert spec_for(outside_assets={"crypto": 50_000}).bucket_bounds["crypto"][1] < 0.10
    business = spec_for(outside_assets={"business": 5_000_000}).bucket_bounds["equity"][1]
    assert business == pytest.approx(1 - personal.MAX_EQUITY_CAP_CUT)
    assert spec_for(outside_assets={"home_equity": 800_000}).stats["funded_ratio"] > spec_for().stats["funded_ratio"]
    assert spec_for(outside_assets={"debts": 80_000}).stats["funded_ratio"] < spec_for().stats["funded_ratio"]


def test_withdrawals_in_the_next_three_years_are_held_in_bonds():
    assert spec_for(short_term_withdrawals=True).bucket_bounds["bonds"][0] == personal.DEFAULT_SHORT_TERM_FLOOR
    spec = spec_for(short_term_withdrawals=True, short_term_amount=60_000)
    assert spec.bucket_bounds["bonds"][0] == pytest.approx(0.4)
    assert mix(spec)["bonds"] >= 0.4 - 1e-6
    assert spec_for(short_term_withdrawals=False, short_term_amount=60_000).bucket_bounds["bonds"][0] == 0


def test_must_have_payments_due_soon_are_held_in_bonds_and_counted_once():
    """Support paid from the account starting next year is money leaving it soon, whether or not the client calls
    it a withdrawal; a 36-month total that includes it is not added on top; a reserve is held, not spent."""
    support = spec_for(dependents=2, dependent_support=10_000, dependent_support_years=15)
    assert support.bucket_bounds["bonds"][0] == pytest.approx(30_000 / 150_000)
    assert mix(support)["bonds"] >= 0.2 - 1e-6
    # total risk follows the most left for stocks (an 80/20 mix's), so the rest isn't made riskier to compensate
    assert support.risk_budget == pytest.approx(0.8) and support.fallback.risk_budget == pytest.approx(1.0)
    assert any("80%/20% stock/bond" in r for r in support.reasons)
    same = spec_for(dependents=2, dependent_support=10_000, dependent_support_years=15, short_term_withdrawals=True,
                    short_term_amount=30_000)  # the same $30,000, mentioned twice
    assert same.bucket_bounds["bonds"][0] == pytest.approx(0.2) and same.stats["funded_ratio"] == pytest.approx(
        support.stats["funded_ratio"])
    reserve = spec_for(emergency_fund=15_000)
    assert reserve.bucket_bounds["bonds"][0] == pytest.approx(0.1) and reserve.stats["funded_ratio"] == pytest.approx(
        spec_for().stats["funded_ratio"])
    assert spec_for(goals=BASE["goals"] + [{"name": "Trip", "amount": 30_000, "start_age": 36, "essential": False}]
                    ).bucket_bounds["bonds"][0] == 0  # a nice-to-have can be skipped after a crash


def test_paid_out_dividends_lower_projected_growth_not_the_mix():
    kept, paid = (whatif.build_plan(intake_with(reinvest_dividends=r), UNIVERSE, WINDOW, 0.04) for r in (True, False))
    assert paid.expected_return < kept.expected_return and paid.weights.equals(kept.weights)


def test_personal_limits_that_cannot_be_met_fall_back_instead_of_failing():
    spec = spec_for(esg_preference="require", short_term_withdrawals=True, short_term_amount=1e7)
    assert spec.fallback is not None
    result = build_portfolio(WINDOW, UNIVERSE, spec)  # would be infeasible with an 80% bond floor
    assert abs(result.weights.sum() - 1) < 1e-9 and RELAXED_NOTE in result.explanation


# ---- Validation ----
def test_new_answers_are_validated():
    intake = model.new_intake("individual")
    errors = model.set_values(intake, {"outside_assets": {"yacht": 1}, "short_term_withdrawals": "maybe",
                                       "account_type": "pension", "dependents": -1})
    assert len(errors) == 4
    assert model.set_values(intake, {"outside_assets": {"home_equity": 300_000, "cash": 0}}) == []
    assert intake["outside_assets"] == {"home_equity": 300_000.0}
    schema = model.json_schema("individual")["properties"]
    assert schema["short_term_withdrawals"]["type"] == "boolean" and "home_equity" in schema["outside_assets"]["properties"]


# ---- Contribution limits ----
def test_contribution_limits():
    check = personal.contribution_check
    assert check(None, 30, 5_000) is None
    assert check("taxable", 30, 50_000)["status"] == "no_limit"
    assert check("tfsa", 30, 6_000, year=2026)["status"] == "within"
    tfsa = check("tfsa", 35, 12_000, year=2026)
    assert tfsa["status"] == "check" and "C$109,000" in tfsa["message"]  # never-used room since 2009
    assert check("tfsa", 30, 8_000, room=5_000, year=2026)["status"] == "over"
    assert personal.tfsa_room_if_never_used(age=60, year=2027) == 116_500
    rrsp = check("rrsp", 40, 12_000, income=50_000, year=2026)
    assert rrsp["status"] == "check" and "C$9,000" in rrsp["message"]  # 18% of income
    assert check("rrsp", 40, 9_000, income=50_000, year=2026)["status"] == "within"
    assert check("rrsp", 72, 1_000, year=2026)["status"] == "over"
    assert check("401k", 40, 24_500, year=2026)["status"] == "within"
    assert check("401k", 40, 25_000, year=2026)["status"] == "over"
    assert check("401k", 55, 32_500, year=2026)["limit"] == 32_500  # catch-up at 50+
    assert check("401k", 61, 1, year=2026)["limit"] == 35_750  # larger catch-up at 60-63
    assert check("401k", 40, 25_500, year=2027)["status"] == "within"
    assert check("roth_ira", 52, 8_600, year=2026)["status"] == "within"
    roth = check("roth_ira", 30, 7_000, income=160_000, year=2026)
    assert roth["status"] == "check" and "single" in roth["message"]  # depends on filing status
    assert check("roth_ira", 30, 7_000, income=300_000, year=2026)["status"] == "over"
    assert check("traditional_ira", 30, 0, year=2026)["status"] == "no_plan"
    assert check("401k", 40, 10_000, year=2030)["limit"] == personal.LIMITS[max(personal.LIMITS)]["401k"]


# ---- The assistant asks for them once, with everything else ----
def test_assistant_offers_extras_in_the_same_message_and_never_waits_for_them(monkeypatch):
    from models import risk
    from services import assistant, profile
    state = {"intake": model.new_intake("individual")}
    monkeypatch.setattr(profile, "intake", lambda: state["intake"])
    monkeypatch.setattr(profile, "update", lambda values: model.set_values(state["intake"], values))
    monkeypatch.setattr(profile, "risk_status", lambda: risk.describe(state["intake"]))

    first = assistant.call_tool("get_intake_status", {}, None)
    assert first["ask_all_of_these"] and "optional_extras_not_given" in first["instruction"]
    assert {e["variable"] for e in first["optional_extras_not_given"]} == set(model.OPTIONAL_EXTRAS)

    out = assistant.call_tool("set_client_info", {"updates": {**BASE, "account_type": "tfsa", "age": 5}}, None)
    assert out["errors"] and "fixing" in out["instruction"]  # errors go in the same single message
    out = assistant.call_tool("set_client_info", {"updates": {"age": 35}}, None)
    assert out["portfolio_ready"] and "get_portfolio" in out["instruction"]
    assert out["account_check"]["status"] == "check"  # C$12,000 a year > C$7,000 of new TFSA room


def test_saved_extras_come_back_after_a_refresh():
    from services import persist
    intake = intake_with(account_type="rrsp", outside_assets={"home_equity": 250_000}, short_term_withdrawals=True,
                         reinvest_dividends=False, risk_capacity="medium")
    restored = persist.restore(persist.dumps(persist.snapshot({"client_intake": intake})))["client_intake"]
    assert {k: restored[k] for k in NEUTRAL | {"account_type": 0, "risk_capacity": 0}} == {
        k: intake[k] for k in NEUTRAL | {"account_type": 0, "risk_capacity": 0}}
