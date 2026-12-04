"""Settings: the investor's profile, risk tolerance and portfolio constraints.

Every field is a variable from models/intake.py and is saved through it as soon as it changes,
so the limits, choices and validation are the model's own.
"""
import streamlit as st

from services import profile
from ui import components as ui
from ui import format as fmt

NEEDED = {"age": "your age", "investable_assets": "investable assets", "goals": "at least one goal",
          "risk_answers": "the risk questions"}


def save(name: str, key: str) -> None:
    """Widget callback: stores the widget's value as an intake variable."""
    profile.update({name: st.session_state[key]})


def save_answer(question: str) -> None:
    """Widget callback: stores one risk answer (answers accumulate in the intake)."""
    choice = st.session_state[f"risk-{question}"]
    if choice is not None:
        profile.update({"risk_answers": {question: choice}})


def number(name: str, label: str, step: int = 1, placeholder: str | None = None) -> None:
    """A number field bound to an intake variable, using the variable's own limits."""
    f = profile.field(name)
    stored = profile.get(name)  # the intake keeps dollars as floats; whole dollars are shown
    st.number_input(label, min_value=int(f.minimum) if f.minimum is not None else None,
                    max_value=int(f.maximum) if f.maximum is not None else None, step=step,
                    value=None if stored is None else int(round(stored)), placeholder=placeholder,
                    key=f"set-{name}",
                    on_change=save, args=(name, f"set-{name}"))
    if profile.error(name):
        st.error(profile.error(name))


def section(title: str, intro: str):
    """A settings section: title and intro on the left, fields on the right."""
    side, body = st.columns([1, 2.1], gap="large")
    with side:
        st.html(f'<div class="settings-head"><h2>{title}</h2><p>{intro}</p></div>')
    return body


ui.page_header("Settings", "Your answers shape every portfolio the manager builds. "
                           "They are kept for this browser session.")
missing = [NEEDED[m] for m in profile.missing_required() if m in NEEDED]
ui.note("Still needed before a portfolio can be built: " + ", ".join(missing) + "." if missing
        else "Your profile has everything needed to build a portfolio.")
ui.gap(16)

with section("About you", "Who the portfolio is for and what you can invest."):
    a, b = st.columns(2)
    with a:
        number("age", "Age", placeholder="Years")
        number("annual_savings", "Added each year", step=1000, placeholder="Dollars")
        number("emergency_fund", "Needed at short notice", step=1000, placeholder="Dollars")
    with b:
        number("investable_assets", "Investable assets", step=1000, placeholder="Dollars")
        number("savings_until_age", "Adding savings until age", placeholder="Age")

ui.divider()

with section("Risk tolerance", "Five questions, scored by the model from 1 (cautious) to 10 (aggressive)."):
    answers = profile.get("risk_answers", {})
    for key, q in profile.RISK_QUESTIONS.items():
        st.pills(q.text, list(q.options), format_func=lambda o, q=q: q.options[o][0],
                 default=answers.get(key), key=f"risk-{key}", wrap=True, required=True, on_change=save_answer, args=(key,))
        ui.gap(6)
    tolerance = profile.risk_tolerance()
    with ui.card("tolerance"):
        ui.label("Your risk tolerance",
                 f"{tolerance:.1f} of 10" if tolerance is not None
                 else f"{len(profile.get('risk_answers', {}))} of {len(profile.RISK_QUESTIONS)} answered")
        ui.meter(tolerance)

ui.divider()

with section("Constraints", "Limits the optimizer must respect, whatever the expected return."):
    st.segmented_control("ESG ratings", profile.ESG_CHOICES, format_func=profile.ESG_LABELS.get,
                         default=profile.get("esg_preference", "none"), required=True, key="words-esg",
                         on_change=save, args=("esg_preference", "words-esg"))
    ui.gap(4)
    st.multiselect("Investments to avoid", profile.CATEGORIES, format_func=fmt.label,
                   default=profile.get("excluded_categories", []), placeholder="None",
                   key="set-excluded", on_change=save, args=("excluded_categories", "set-excluded"))
