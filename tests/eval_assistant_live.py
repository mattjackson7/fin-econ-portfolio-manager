"""Live check of the assistant against the real OpenAI API (costs a few cents; needs OPENAI_API_KEY).

Not collected by a plain `pytest` run (the file name doesn't start with test_). Run it with:
    python3 -m pytest -q tests/eval_assistant_live.py

A simulated client says hello, gets ONE message asking for everything the model needs, answers it
in one go, and must get a built portfolio in that same turn: two assistant turns in all.
"""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from models import intake as model  # noqa: E402
from models import risk  # noqa: E402
from services import assistant, demo, profile  # noqa: E402

KEY = assistant.api_key()
pytestmark = pytest.mark.skipif(not KEY, reason="needs OPENAI_API_KEY")

ANSWERS = ("I'm 30 and have $50,000 to invest. I'll add about $8,000 a year until I retire at 65. "
           "The goal is retirement income of $3,000 a month from 65 to 90. I could live with a 25% drop "
           "in a bad year, I'd like about 80% in stocks, and I'd rate myself a 7 out of 10.")


def tools_called(messages, start):
    return [c["function"]["name"] for m in messages[start:] for c in m.get("tool_calls") or []]


@pytest.fixture
def session(monkeypatch):
    state = {"intake": model.new_intake("individual")}
    monkeypatch.setattr(profile, "intake", lambda: state["intake"])
    monkeypatch.setattr(profile, "update", lambda values: model.set_values(state["intake"], values))
    monkeypatch.setattr(profile, "risk_status", lambda: risk.describe(state["intake"]))
    return state


def test_a_new_client_gets_a_portfolio_within_two_turns(session):
    import openai

    from services.model_source import ModelSource

    client, name, source = openai.OpenAI(api_key=KEY), assistant.model_name(), ModelSource()
    messages = [{"role": "user", "content": "Hi! I'd like to start investing."}]
    first = assistant.run_turn(client, name, messages, source)
    numbered = re.findall(r"^\s*\d+[.)]", first, flags=re.M)
    assert len(numbered) >= 3, f"Expected one checklist asking for everything, got:\n{first}"

    start = len(messages)
    messages.append({"role": "user", "content": ANSWERS})
    second = assistant.run_turn(client, name, messages, source)
    assert model.is_complete(session["intake"]), json.dumps(session["intake"], default=str)
    assert "get_portfolio" in tools_called(messages, start), f"No portfolio in turn two:\n{second}"
    assert "one more thing" not in second.lower()


@pytest.mark.parametrize("attempt", range(5))
def test_the_demo_script_records_the_demo_client_every_time(session, attempt):
    """The class demo, spoken live: script line 1 builds the demo client's portfolio in one turn, and line 2
    (the kids) records the dependents and presents the change. Repeated to catch run-to-run differences."""
    import openai

    from services.model_source import ModelSource

    import streamlit as st

    from services.model_source import TRAIL_PREVIOUS, TRAIL_SEEN

    for k in (TRAIL_SEEN, TRAIL_PREVIOUS):  # each attempt is a new client
        st.session_state.pop(k, None)
    client, name, source = openai.OpenAI(api_key=KEY), assistant.model_name(), ModelSource()
    messages = [{"role": "assistant", "content": "Hi, I'm the Stratos assistant. Tell me about your goals."}]
    for step, line in enumerate(demo.SCRIPT):
        start = len(messages)
        messages.append({"role": "user", "content": line})
        reply = assistant.run_turn(client, name, messages, source)
        assert demo.matches(session["intake"], step), json.dumps(session["intake"], default=str)
        assert "get_portfolio" in tools_called(messages, start), f"No portfolio after line {step + 1}:\n{reply}"


def test_a_client_who_gives_only_the_basics_still_gets_a_portfolio(session):
    """Rehearsals kept stalling on "one more question". Age and amount alone must build the portfolio in
    the same turn, with the assumptions said out loud."""
    import openai

    from services.model_source import ModelSource

    client, name, source = openai.OpenAI(api_key=KEY), assistant.model_name(), ModelSource()
    messages = [{"role": "user", "content": "I'm 40 and I have $100,000 to invest. Just build me something sensible."}]
    reply = assistant.run_turn(client, name, messages, source)
    assert model.is_complete(session["intake"]), json.dumps(session["intake"], default=str)
    assert "get_portfolio" in tools_called(messages, 1), f"No portfolio:\n{reply}"
