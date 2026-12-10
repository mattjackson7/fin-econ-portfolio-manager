"""The class demo: the demo client's numbers stay as rehearsed, the explanation is complete, builds are
repeatable, and the "Try an example" button ends with the right portfolio even when OpenAI fails."""
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from models.estimation import daily_returns  # noqa: E402
from models.intake import new_intake, set_values, to_profile  # noqa: E402
from models.portfolio import build_portfolio  # noqa: E402
from models.spec import profile_to_spec  # noqa: E402
from models.universe import PRICES_FILE, load_universe  # noqa: E402
from services import demo  # noqa: E402

pytestmark = pytest.mark.skipif(not PRICES_FILE.exists(), reason="no price data")


@pytest.fixture(scope="module")
def market():
    universe = load_universe()
    returns = daily_returns(pd.read_csv(PRICES_FILE, index_col=0, parse_dates=True)).iloc[-504:]
    return universe, returns


def build(market, steps):
    universe, returns = market
    intake = new_intake("individual")
    for s in range(steps):
        assert set_values(intake, demo.CANON[s]) == []
    return build_portfolio(returns, universe, profile_to_spec(to_profile(intake, universe)))


def mix(result, universe):
    return result.weights.groupby(universe.loc[result.weights.index, "bucket"]).sum()


def test_demo_client_numbers_are_as_rehearsed(market):
    universe, _ = market
    first, second = build(market, 1), build(market, 2)
    assert 0.80 <= mix(first, universe)["equity"] <= 0.90
    assert 0.35 <= mix(second, universe)["equity"] <= 0.55
    assert mix(second, universe)["bonds"] >= 0.45
    steps = {s["key"]: s for s in second.trace}
    assert {"willingness", "funded", "capacity", "dependents", "risk_used", "horizon", "optimizer"} <= set(steps)
    assert steps["funded"]["value"] == "71% funded" and "Support for dependents" in steps["funded"]["detail"]
    assert steps["dependents"]["value"] == "5.1 → 4.6"
    assert {s["key"] for s in first.trace}.isdisjoint({"dependents"})
    assert first.trace[-1]["key"] == "optimizer" and "stocks" in first.trace[-1]["value"]


def test_the_same_answers_always_give_the_same_portfolio(market):
    a, b = build(market, 2), build(market, 2)
    pd.testing.assert_series_equal(a.weights, b.weights)
    assert a.trace == b.trace


def test_matching_ignores_goal_names_and_defaults():
    intake = new_intake("individual")
    set_values(intake, {**demo.CANON[0], "esg_preference": "none",
                        "goals": [{**g, "name": g["name"].upper()} for g in demo.CANON[0]["goals"]]})
    assert demo.matches(intake, 0) and not demo.matches(intake, 1)
    set_values(intake, {"self_rating": 7})
    assert not demo.matches(intake, 0)


def test_example_button_survives_openai_being_down(monkeypatch):
    """OpenAI unreachable: both script lines still end with the demo client's portfolio, explained."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")  # nothing listens here: connection refused
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300)
    garbled = new_intake("individual")  # a misheard voice attempt left wrong and partial answers behind
    assert set_values(garbled, {"age": 53, "emergency_fund": 20_000, "equity_limit": 0.5}) == []
    at.session_state["client_intake"] = garbled
    at.run()
    at.switch_page("views/assistant.py").run()
    assert not at.exception, at.exception

    at.button(key="assistant-example").click().run()
    assert not at.exception, at.exception
    messages = at.session_state["assistant_messages"]
    assert messages[-2] == {"role": "user", "content": demo.SCRIPT[0]}
    assert messages[-1]["content"].startswith("Here's your portfolio:")
    assert messages[-1]["attachments"] == [{"kind": "portfolio"}]
    assert demo.matches(at.session_state["client_intake"], 0)
    assert at.session_state["client_intake"]["emergency_fund"] is None  # the stray answers were cleared
    assert at.session_state["client_intake"]["equity_limit"] is None

    at.button(key="assistant-example").click().run()
    assert not at.exception, at.exception
    reply = at.session_state["assistant_messages"][-1]["content"]
    assert reply.startswith("Thanks, that changes the plan.") and "two people relying on you" in reply
    assert demo.matches(at.session_state["client_intake"], 1)
    assert not [b for b in at.button if b.key == "assistant-example"]  # nothing left to send

    at.switch_page("views/portfolio.py").run()
    assert not at.exception, at.exception
    page = " ".join(str(getattr(e, "body", "")) for e in at.get("html"))
    assert "What changed since the last portfolio" in page and "Why this portfolio" in page


def test_unfinished_tool_calls_are_dropped_before_calling_openai():
    from services.assistant import complete_history, for_api

    call = {"id": "c1", "type": "function", "function": {"name": "get_portfolio", "arguments": "{}"}}
    done = [{"role": "assistant", "content": None, "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": "{}"}]
    history = [{"role": "user", "content": "hi"}, *done, {"role": "assistant", "content": "ok"},
               {"role": "user", "content": "and now?"},
               {"role": "assistant", "content": None, "tool_calls": [{**call, "id": "c2"}]},  # cut off: no result
               {"role": "tool", "tool_call_id": "zz", "content": "{}"}]  # a result with no call
    assert complete_history(history) == history[:5]
    assert all("attachments" not in m for m in for_api(history))


def test_a_cut_off_turn_is_finished_on_the_next_run(monkeypatch):
    """A rerun stopped the example's turn midway (a dangling tool call, no reply): the next run finishes it."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    at = AppTest.from_file(str(ROOT / "app" / "Home.py"), default_timeout=300)
    at.session_state["assistant_messages"] = [
        {"role": "assistant", "content": "Hi"}, {"role": "user", "content": demo.SCRIPT[0]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "set_client_info", "arguments": "{}"}}]}]
    at.session_state["assistant_pending"] = {"start": 1, "scripted": 0, "attempts": 0}
    at.run()
    at.switch_page("views/assistant.py").run()
    assert not at.exception, at.exception
    messages = at.session_state["assistant_messages"]
    assert [m["role"] for m in messages] == ["assistant", "user", "assistant"]
    assert messages[-1]["content"].startswith("Here's your portfolio:")
    assert "assistant_pending" not in at.session_state


def test_the_capital_market_line_works_as_in_the_textbook(market):
    """Two-fund separation: the risky frontier never rises above the CML and touches it at the tangency;
    after the kids the client holds tangency + T-bills (on the CML, y = y*); before, y* > 1 would need
    borrowing, so the portfolio sits beyond the tangency on the frontier with a lower Sharpe ratio."""
    import numpy as np

    from models.frontier import complete_portfolio, efficient_frontier, estimates, risk_return, risky, tangency

    universe, returns = market
    rf = 0.04
    for steps, beyond in ((1, True), (2, False)):
        intake = new_intake("individual")
        for s in range(steps):
            set_values(intake, demo.CANON[s])
        spec = profile_to_spec(to_profile(intake, universe))
        est = estimates(returns, universe, spec, rf)
        frontier = efficient_frontier(risky(est), spec)
        tan = tangency(frontier, rf)
        cml = rf + tan["sharpe"] * frontier["volatility"]
        assert (frontier["expected_return"] <= cml + 1e-9).all()  # nothing beats the CML
        point = risk_return(build_portfolio(returns, universe, spec).weights, est)
        c = complete_portfolio(point, tan, rf, spec.risk_aversion)
        assert c["beyond"] == beyond and (c["y_star"] > 1) == beyond
        assert c["sharpe"] <= c["tangency_sharpe"] + 1e-9  # no portfolio beats the tangency's Sharpe ratio
        if not beyond:
            assert c["on_cml"] and c["y"] == pytest.approx(c["y_star"], abs=0.03)
    assert not np.isnan(tan["volatility"])
