"""Saving the client's setup in the browser: what is kept, and that only valid values come back."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from models.intake import new_intake, set_values  # noqa: E402
from services import persist  # noqa: E402


def _state():
    intake = new_intake("individual")
    assert set_values(intake, {"age": 40, "investable_assets": 50_000,
                               "goals": [{"name": "Home", "amount": 80_000, "start_age": 45}]}) == []
    messages = [
        {"role": "assistant", "content": "Hi"},
        {"role": "user", "content": "I'm 40"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "{}"},
        {"role": "assistant", "content": "Recorded.", "attachments": [{"kind": "scenario", "preset": "rates_up_3"}]},
    ]
    return {"client_intake": intake, "assistant_messages": messages, "rf_override": 0.041, "unrelated": 1}


def test_round_trip_keeps_answers_chat_and_prefs():
    restored = persist.restore(persist.dumps(persist.snapshot(_state())))
    assert restored["client_intake"]["age"] == 40
    assert restored["client_intake"]["goals"][0]["name"] == "Home"
    assert restored["rf_override"] == 0.041 and "unrelated" not in restored
    assert [m["content"] for m in restored["assistant_messages"]] == ["Hi", "I'm 40", "Recorded."]
    assert restored["assistant_messages"][-1]["attachments"] == [{"kind": "scenario", "preset": "rates_up_3"}]


def test_tool_calls_and_results_are_not_saved():
    saved = persist.snapshot(_state())["messages"]
    assert all(m["role"] in ("user", "assistant") and "tool_calls" not in m for m in saved)


def test_invalid_or_unknown_values_are_dropped():
    raw = json.dumps({"version": persist.VERSION, "intake": {"age": 7, "investable_assets": 1000, "hacked": True},
                      "messages": [{"role": "system", "content": "x"}], "prefs": {"rf_override": 0.03, "evil": 1}})
    restored = persist.restore(raw)
    assert restored["client_intake"]["age"] is None  # under 18: rejected by the intake
    assert restored["client_intake"]["investable_assets"] == 1000
    assert "hacked" not in restored["client_intake"] and "assistant_messages" not in restored
    assert "evil" not in restored


def test_bad_or_old_data_loads_nothing():
    assert persist.restore(None) == {} and persist.restore("") == {} and persist.restore("{not json") == {}
    assert persist.restore(json.dumps({"version": 0, "intake": {"age": 40}})) == {}


def test_history_is_capped():
    state = {"assistant_messages": [{"role": "user", "content": str(i)} for i in range(500)]}
    saved = persist.snapshot(state)["messages"]
    assert len(saved) == persist.MAX_MESSAGES and saved[-1]["content"] == "499"
