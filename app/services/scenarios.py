"""The scenario chosen on the Scenarios page, kept in session_state["scenario_state"] (and saved in
the browser by services/persist.py) so the assistant can read it and open a chart there.

    {"preset": "rates_up_3" | None, "shock": {...custom shock...}, "co_move": True,
     "portfolio": "optimized" | "current"}

"optimized" (the default) is the portfolio the assistant presents and every goal chance is planned on;
"current" is the demo account's holdings today, which drift from it between reviews.

A preset (models/shocks.PRESETS) wins over the custom shock. Nothing here touches the portfolio.
"""
from __future__ import annotations

import streamlit as st

from models.shocks import PRESETS, clean_shock

STATE = "scenario_state"
WIDGET_PREFIX = "scenario-"
DEFAULT = {"preset": "rates_up_3", "shock": {}, "co_move": True, "portfolio": "optimized"}


def clean(state) -> dict:
    """Takes a state of any shape (e.g. from the browser or the assistant); returns a valid one."""
    state = state if isinstance(state, dict) else {}
    preset = state.get("preset")
    return {"preset": preset if preset in PRESETS else None,
            "shock": clean_shock(state.get("shock") if isinstance(state.get("shock"), dict) else {}),
            "co_move": bool(state.get("co_move", True)),
            "portfolio": "current" if state.get("portfolio") == "current" else "optimized"}


def get() -> dict:
    """The scenario in use: the saved one, or the default (rates up 3 points) the first time."""
    raw = st.session_state.get(STATE)
    return dict(DEFAULT) if raw is None else clean(raw)


def put(state: dict) -> None:
    st.session_state[STATE] = clean(state)


def open_in_tab(state: dict) -> None:
    """Shows this scenario on the Scenarios page next time it is drawn (its controls start from it)."""
    put(state)
    for k in [k for k in st.session_state if isinstance(k, str) and k.startswith(WIDGET_PREFIX)]:
        del st.session_state[k]


def label(state: dict) -> str:
    """A scenario in words, e.g. "Rates +3 pts" or "Custom: oil price +50%"."""
    from models.shocks import describe_shock

    state = clean(state)
    return PRESETS[state["preset"]].label if state["preset"] else f"Custom: {describe_shock(state['shock'])}"
