"""The client's answers for this session, kept as a models.intake intake.

Settings and Goals read and write through these functions; validation is models/intake.py's,
so the dashboard, a plain form and the planned chat all accept exactly the same values.
Answers last for the browser session (they are not saved to disk yet).
"""
from __future__ import annotations

import streamlit as st

from models import intake as model
from models import risk as risk_model

_KEY = "client_intake"
_ERRORS = "client_intake_errors"

ESG_CHOICES = tuple(model.ESG_MIN_SCORE)
ESG_LABELS = {"none": "No preference", "prefer": "Prefer high ratings", "require": "Require high ratings"}
CATEGORIES = model.CATEGORIES


def intake() -> dict:
    """Returns this session's intake (individual client), creating it on first use."""
    if _KEY not in st.session_state:
        st.session_state[_KEY] = model.new_intake("individual")
    return st.session_state[_KEY]


def get(name: str, default=None):
    """Takes a variable name; returns its value, or default if not answered."""
    value = intake().get(name)
    return default if value is None else value


def update(values: dict) -> list[str]:
    """Takes {variable: value}; stores the valid ones and returns readable errors for the rest.
    The errors are also kept per variable for error(name)."""
    errors = model.set_values(intake(), values)
    store = st.session_state.setdefault(_ERRORS, {})
    for name in values:
        store.pop(name, None)
    for e in errors:
        name, _, message = e.partition(": ")
        store[name] = message
    return errors


def error(name: str) -> str | None:
    """Returns the last validation error for a variable, if any."""
    return st.session_state.get(_ERRORS, {}).get(name)


def field(name: str) -> model.Field:
    """Returns the intake's definition of a variable (question, limits, choices)."""
    return model.FIELD[name]


def risk_tolerance() -> float | None:
    """Returns the 1-10 risk tolerance once the risk answers pin it down (models/risk.py), else None."""
    return risk_model.tolerance(intake()) if risk_model.settled(intake()) else None


def risk_status() -> dict:
    """Returns where the risk estimate stands: each answer's implied risk aversion, the estimate,
    whether it is settled, and which answers are still needed (models/risk.describe)."""
    return risk_model.describe(intake())


def goals() -> list[dict]:
    """Returns the client's goals as stored by the intake (name, amount, start_age, ...)."""
    return list(get("goals", []))


def add_goal(goal: dict) -> list[str]:
    """Takes one goal dict; appends it if valid. Returns readable errors."""
    return update({"goals": goals() + [goal]})


def remove_goal(index: int) -> None:
    """Removes the goal at a position."""
    remaining = goals()
    remaining.pop(index)
    update({"goals": remaining})


def missing_required() -> list[str]:
    """Returns the questions still needed before a portfolio can be built, in asking order."""
    return [f.name for f in model.missing(intake(), include_optional=False)]
