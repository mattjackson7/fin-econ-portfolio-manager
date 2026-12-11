"""Tests for the assistant's tools and conversation loop, with a stand-in for the OpenAI client."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from openai.types.chat import ChatCompletion  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from models import intake as model  # noqa: E402
from services import assistant, profile  # noqa: E402


@pytest.fixture
def session(monkeypatch):
    """A client intake held in a plain dict instead of Streamlit's session."""
    from models import risk
    state = {"intake": model.new_intake("individual")}
    monkeypatch.setattr(profile, "intake", lambda: state["intake"])
    monkeypatch.setattr(profile, "update", lambda values: model.set_values(state["intake"], values))
    monkeypatch.setattr(profile, "risk_status", lambda: risk.describe(state["intake"]))
    return state


def reply(text=None, calls=()):
    """Builds a Chat Completions response: either text or tool calls [(name, arguments)]."""
    tool_calls = [{"id": f"call{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                  for i, (n, a) in enumerate(calls)] or None
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "tool_calls" if tool_calls else "stop",
                     "message": {"role": "assistant", "content": text, "tool_calls": tool_calls}}]})


class FakeClient:
    """Returns the given responses in order and records what was sent."""

    def __init__(self, *responses):
        self.responses, self.sent = list(responses), []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.sent.append(kwargs)
        return self.responses.pop(0)


def test_answers_are_recorded_through_the_intake(session):
    client = FakeClient(
        reply(calls=[("set_client_info", {"updates": {"age": 32, "investable_assets": 120000}})]),
        reply("Thanks! What are you saving for?"))
    messages = [{"role": "user", "content": "I'm 32 with 120k saved"}]
    text = assistant.run_turn(client, "m", messages, source=None)
    assert text == "Thanks! What are you saving for?"
    assert session["intake"]["age"] == 32 and session["intake"]["investable_assets"] == 120000
    result = json.loads(messages[2]["content"])  # user, assistant tool call, tool result, assistant
    assert result["errors"] == [] and result["ask_all_of_these"] == [] and result["portfolio_ready"]
    assert client.sent[0]["messages"][0]["role"] == "system" and len(client.sent[0]["tools"]) == 11


def test_invalid_answers_come_back_as_errors(session):
    result = assistant.call_tool("set_client_info", {"updates": {"age": 5, "investable_assets": 1000}}, None)
    assert result["stored"] == ["investable_assets"] and any(e.startswith("age:") for e in result["errors"])


def test_status_reports_the_risk_estimate(session, monkeypatch):
    monkeypatch.setattr(profile, "risk_status", lambda: __import__("models.risk").risk.describe(session["intake"]))
    status = assistant.call_tool("get_intake_status", {}, None)
    assert "target_return" in status["risk_status"]["any_of_these_kinds_counts"]
    assistant.call_tool("set_client_info", {"updates": {"max_loss": 0.2, "certainty_equivalent": 0.03}}, None)
    status = assistant.call_tool("get_intake_status", {}, None)
    assert status["risk_status"]["estimate_tolerance_1_to_10"] is not None
    assert not status["portfolio_ready"]  # still needs the age and the amount


def test_what_if_needs_a_complete_profile(session):
    assert assistant.call_tool("what_if", {"question": "earliest_age", "amount": 250000}, None)["error"]


def test_portfolio_waits_for_complete_information(session):
    assert assistant.call_tool("get_portfolio", {}, None)["error"] == "Information incomplete"


def test_a_failing_tool_is_reported_not_raised(session):
    client = FakeClient(reply(calls=[("get_portfolio", {})]), reply("Done"))
    session["intake"] = None  # makes the tool fail
    messages = [{"role": "user", "content": "hi"}]
    assert assistant.run_turn(client, "m", messages, source=None) == "Done"
    assert "error" in json.loads(messages[2]["content"])


def test_turn_stops_if_the_model_never_answers(session):
    client = FakeClient(*[reply(calls=[("get_intake_status", {})]) for _ in range(assistant.MAX_TOOL_ROUNDS)])
    assert "rephrase" in assistant.run_turn(client, "m", [{"role": "user", "content": "hi"}], source=None)


def test_key_and_model_settings(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    none = tmp_path / "missing.env"
    assert assistant.api_key({}, none) is None and assistant.model_name({}, none) == assistant.DEFAULT_MODEL
    env = tmp_path / ".env"
    env.write_text('# comment\nexport OPENAI_API_KEY="from-file"\nOTHER=x\n')
    assert assistant.api_key({}, env) == "from-file"
    assert assistant.api_key({"OPENAI_API_KEY": "k"}) == "k"
    monkeypatch.setenv("OPENAI_MODEL", "other")
    assert assistant.model_name({}, none) == "other"


def test_page_without_a_key_explains_how_to_add_one(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(assistant, "ENV_FILE", tmp_path / "missing.env")
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=30)
    at.run()
    at.switch_page("views/assistant.py").run()
    assert not at.exception
    shown = " ".join([m.value for m in at.markdown] + [str(getattr(e, "value", "")) for e in at.main])
    assert "OPENAI_API_KEY" in shown


def test_quotes_and_spaces_around_keys_are_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", ' "sk-abc" ')
    assert assistant.api_key({}, tmp_path / "none.env") == "sk-abc"
    monkeypatch.setenv("OPENAI_API_KEY", "''")
    assert assistant.api_key({}, tmp_path / "none.env") is None


def test_everything_still_needed_is_asked_for_at_once(session):
    status = assistant.call_tool("get_intake_status", {}, None)
    asked = [q["variable"] for q in status["ask_all_of_these"]]
    assert asked[:3] == ["age", "investable_assets", "goals"]  # one message asks for what shapes the plan most
    assert {"annual_savings", "max_loss", "stock_share", "self_rating"} <= set(asked)
    assert "checklist" in status["instruction"] and "no ESG preference" in status["assumed_defaults"]


def test_two_answers_are_enough_and_the_rest_is_assumed_out_loud(session):
    out = assistant.call_tool("set_client_info", {"updates": {"age": 30, "investable_assets": 50000,
                                                              "annual_savings": 5000}}, None)
    assert out["portfolio_ready"] and out["ask_all_of_these"] == [] and "get_portfolio" in out["instruction"]
    said = " ".join(out["assumed_defaults"])
    assert "average risk tolerance" in said and "retirement at 65" in said and "until 65" in said


def test_answering_the_checklist_makes_the_portfolio_ready(session):
    out = assistant.call_tool("set_client_info", {"updates": {
        "age": 30, "investable_assets": 50000, "annual_savings": 8000, "savings_until_age": 65,
        "goals": [{"name": "Retirement income", "amount": 3000, "start_age": 65, "end_age": 90, "per_year": 12}],
        "max_loss": 0.25, "stock_share": 0.8, "self_rating": 7}}, None)
    assert out["portfolio_ready"] and out["ask_all_of_these"] == [] and "get_portfolio" in out["instruction"]


class ScenarioSource:
    """Stands in for the model source: one fixed scenario outcome."""

    def __init__(self):
        from services.contracts import FactorImpact, FundImpact, GoalChange, GrowthProjection, ScenarioOutcome
        proj = GrowthProjection(years=(2026, 2027), median=(100.0, 104.0), lower=(90.0, 92.0), upper=(110.0, 118.0),
                                likelihood=0.8, annual_return=0.04)
        self.outcome = ScenarioOutcome(
            name="Rates +3 pts", description="The Fed raises rates.", portfolio="optimized", impact=-0.09,
            value_before=100_000.0, funds=(FundImpact("SPY", "S&P 500", 0.6, -0.12, -0.072),),
            factors=(FactorImpact("Policy rate", "+3.00 pts", -0.09),), explanation=("A linear estimate.",),
            kind="factor", base=proj, shocked=proj, goals=(GoalChange("Retirement income", 0.8, 0.75),))
        self.calls = []

    def scenario(self, preset=None, shock=None, co_move=True, portfolio="optimized"):
        self.calls.append((preset, shock, co_move, portfolio))
        return self.outcome


def test_a_rates_question_draws_a_scenario_chart_and_the_api_sees_only_its_own_keys(session):
    source = ScenarioSource()
    client = FakeClient(reply(calls=[("run_scenario", {"preset": "rates_up_3"})]),
                        reply("Your portfolio would fall about 9% (see the chart below)."),
                        reply("You're welcome."))
    messages = [{"role": "user", "content": "What happens if interest rates rise 3%?"}]
    assistant.run_turn(client, "m", messages, source)
    assert source.calls == [("rates_up_3", {}, True, "optimized")]  # the portfolio every other page shows
    tool_result = json.loads(messages[2]["content"])
    assert tool_result["immediate_return"] == -0.09 and "_attachment" not in tool_result
    assert messages[-1]["attachments"] == [{"kind": "scenario", "preset": "rates_up_3", "shock": {},
                                            "co_move": True, "portfolio": "optimized"}]
    messages.append({"role": "user", "content": "Thanks"})
    assistant.run_turn(client, "m", messages, source)
    for sent in client.sent:
        for m in sent["messages"]:
            assert set(m) <= set(assistant.API_KEYS), m


def test_a_custom_shock_needs_a_factor(session):
    assert "error" in assistant.call_tool("run_scenario", {"shock": {"oil": 0}}, ScenarioSource())
    source = ScenarioSource()
    out = assistant.call_tool("run_scenario", {"shock": {"oil": 0.5, "equity": -0.1}, "portfolio": "current"}, source)
    assert out["_attachment"]["shock"] == {"oil": 0.5, "equity": -0.1} and source.calls[-1][3] == "current"


def test_the_portfolio_tool_gives_whole_percents_and_goals_in_todays_dollars(session):
    """Review issues 2-3: the assistant quotes the optimizer's mix in whole percents that add up to 100, and
    goals with their amount in today's dollars and in the dollars of the year paid."""
    from services.contracts import DecisionTrail, GoalOutlook, Slice

    class Source:
        def problem(self): return None
        def assessment(self): return None
        def optimization(self, intake): return None
        def holdings(self): return []
        def proposed_trades(self): return []

        def decision_trail(self):
            return DecisionTrail(steps=(), mix=(Slice("equity", 0.334), Slice("bonds", 0.333), Slice("real_assets", 0.333)),
                                 top=(("SPY", "S&P 500", 0.334), ("AGG", "Bonds", 0.333), ("GLD", "Gold", 0.333)))

        def goal_outlook(self, intake):
            return [GoalOutlook(name="Lump sum", probability=0.904, amount=400_000, start_age=55, essential=True,
                                amount_then=594_379, year_paid=2046),
                    GoalOutlook(name="Retirement income", probability=0.6, amount=45_000, start_age=67, end_age=82,
                                payments_per_year=1, amount_then=45_000, year_paid=2026)]

    session["intake"].update({"age": 35, "investable_assets": 150_000})
    out = assistant.call_tool("get_portfolio", {}, Source())
    assert out["target_mix_in_words"] == "34% stocks, 33% bonds, 33% real assets"
    assert sum(out["target_mix_percent"].values()) == 100 == sum(out["target_holdings_percent"].values())
    lump, income = out["goals"]
    assert lump == {"name": "Lump sum", "chance_met": 0.904, "amount_in_todays_dollars": 400_000, "paid": "once, at age 55",
                    "first_payment_in_dollars_of_2046": 594_379, "must_have": True}
    assert income["paid"] == "a year from age 67 to 82"
    assert any("today's dollars" in n for n in out["notes"])
