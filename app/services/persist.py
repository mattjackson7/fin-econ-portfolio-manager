"""Keeps the client's setup in the browser (localStorage), so a refresh doesn't lose it.

What is kept, under the key "stratos:v1":
    intake     the client's answers (validated again by models/intake.py when loaded back)
    messages   the chat as it was shown: what the client and the assistant said, and the charts
               the assistant attached (as parameters, not pictures). Tool calls are not kept.
    prefs      small choices: risk-free rate override, the Scenarios tab's shock, chart periods,
               reading replies aloud

How it works: a tiny component with no visible output (st.components.v2, no extra package).
On a session's first run it asks the browser for what was saved; the answer arrives as the
component's state and triggers a rerun, and hydrate() copies it into st.session_state once.
From then on every run saves the current state (the browser only writes when it changed).
Nothing is saved before the stored copy has been read, so a new tab can never overwrite it.

Where JavaScript can't run (AppTest), the component never answers and the app simply works
without saving.
"""
from __future__ import annotations

import json

import streamlit as st

from models import intake as model

STORAGE_KEY = "stratos:v1"
VERSION = 1
MAX_MESSAGES = 200

# session_state keys
INTAKE = "client_intake"
MESSAGES = "assistant_messages"
_HYDRATED = "persist_hydrated"
# Small preferences: session_state key -> kept as is (must be JSON).
PREF_KEYS = ("rf_override", "scenario_state", "assistant-speak", "period", "horizon")

_JS = """
export default function(component) {
  const { data, setStateValue } = component;
  const KEY = "%s";
  if (!data) return;
  try {
    if (data.mode === "load") {
      setStateValue("stored", window.localStorage.getItem(KEY) ?? "");
    } else if (data.mode === "save" && typeof data.value === "string") {
      if (window.localStorage.getItem(KEY) !== data.value) window.localStorage.setItem(KEY, data.value);
    } else if (data.mode === "clear") {
      window.localStorage.removeItem(KEY);
    }
  } catch (e) {
    // storage disabled (private mode, blocked cookies): keep working without saving
    if (data.mode === "load") setStateValue("stored", "");
  }
}
""" % STORAGE_KEY

_storage = st.components.v2.component("stratos_storage", js=_JS)


# ---- Pure functions (tested without a browser) ----
def _display_messages(messages: list) -> list:
    """Takes the chat history (which includes tool calls and results); returns only what was
    shown: user and assistant text, with any chart attachments, the last MAX_MESSAGES of them."""
    out = []
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        if m.get("tool_calls") or not isinstance(m.get("content"), str) or not m["content"]:
            continue
        kept = {"role": m["role"], "content": m["content"]}
        if isinstance(m.get("attachments"), list) and m["attachments"]:
            kept["attachments"] = [a for a in m["attachments"] if isinstance(a, dict)]
        out.append(kept)
    return out[-MAX_MESSAGES:]


def snapshot(state) -> dict:
    """Takes st.session_state (or any mapping); returns what is saved to the browser."""
    intake = state.get(INTAKE)
    answers = {k: v for k, v in intake.items() if k != "client_type" and v is not None} if intake else {}
    prefs = {k: state[k] for k in PREF_KEYS if k in state and state[k] is not None}
    return {"version": VERSION, "intake": answers, "messages": _display_messages(state.get(MESSAGES)),
            "prefs": prefs}


def dumps(snap: dict) -> str:
    """The snapshot as compact JSON (what the browser stores)."""
    return json.dumps(snap, separators=(",", ":"), sort_keys=True, default=str)


def restore(raw: str | None) -> dict:
    """Takes the stored JSON (or None/""); returns {session_state key: value} to load. Anything
    invalid or out of date is dropped: answers go through models/intake.set_values, so only
    values the model accepts come back."""
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != VERSION:
        return {}
    out = {}
    answers = data.get("intake")
    if isinstance(answers, dict) and answers:
        fresh = model.new_intake("individual")
        known = {k: v for k, v in answers.items() if k in fresh}
        model.set_values(fresh, known)  # invalid values are reported and left unset
        out[INTAKE] = fresh
    messages = _display_messages(data.get("messages"))
    if messages:
        out[MESSAGES] = messages
    prefs = data.get("prefs")
    if isinstance(prefs, dict):
        out.update({k: v for k, v in prefs.items() if k in PREF_KEYS and v is not None})
    return out


# ---- In the app ----
def _has_browser() -> bool:
    """False in AppTest and other runs without a browser connection (no request headers)."""
    try:
        return bool(st.context.headers)
    except Exception:
        return False


def sync() -> None:
    """Call once per run, before any page is drawn: loads the saved setup on a session's first
    run, and saves the current one on every run after that. On the very first run the page waits
    (st.stop) for the browser's answer, a fraction of a second, so widgets are never drawn with
    empty values before the saved ones arrive."""
    if not st.session_state.get(_HYDRATED) and not _has_browser():
        st.session_state[_HYDRATED] = "no-browser"  # tests: nothing to load, nowhere to save
    if st.session_state.get(_HYDRATED) == "no-browser":
        return
    with st.sidebar, st.container(key="persist"):
        if st.session_state.get(_HYDRATED):
            data = {"mode": "save", "value": dumps(snapshot(st.session_state))}
        else:
            data = {"mode": "load"}
        result = _storage(data=data, key="stratos-storage", default={"stored": None},
                          on_stored_change=lambda: None, height=0)
    if not st.session_state.get(_HYDRATED):
        stored = getattr(result, "stored", None)
        if stored is None:  # the browser hasn't answered yet; it reruns the app when it does
            st.stop()
        for k, v in restore(stored).items():  # the next run saves (nothing has changed yet)
            st.session_state[k] = v
        st.session_state[_HYDRATED] = True


def reset() -> None:
    """Forgets everything: the client's answers, the chat and preferences, in this session and
    in the browser (the next save writes an empty setup)."""
    widgets = [k for k in st.session_state if isinstance(k, str) and k.startswith(("set-", "words-", "scenario-", "opt-"))]
    for k in (INTAKE, MESSAGES, *PREF_KEYS, "client_intake_errors", "assistant_reply_audio",
              "trail_seen", "trail_previous", "assistant_pending", "assistant_pending_audio", *widgets):
        st.session_state.pop(k, None)
    # Widgets keep their last value in the browser; new keys make them start empty.
    st.session_state["widget_generation"] = st.session_state.get("widget_generation", 0) + 1


def wkey(name: str) -> str:
    """A widget key that changes after reset(), so the widget is drawn fresh (e.g. "set-age")."""
    gen = st.session_state.get("widget_generation", 0)
    return name if not gen else f"{name}~{gen}"
