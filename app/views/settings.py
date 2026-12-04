"""Settings: the investor's profile, risk tolerance and portfolio constraints.

Every field is a variable from models/intake.py and is saved through it as soon as it changes,
so the limits, choices and validation are the model's own.
"""
import streamlit as st

from services import profile
from ui import components as ui
from ui import format as fmt

NEEDED = {"age": "your age", "investable_assets": "investable assets", "goals": "at least one goal",
          "max_loss": "the largest loss you could accept", "certainty_equivalent": "the 50/50 bet question",
          "max_loss_dollars": "another risk answer", "target_return": "another risk answer",
          "stock_share": "another risk answer", "self_rating": "another risk answer",
          "target_volatility": "another risk answer"}


def save(name: str, key: str) -> None:
    """Widget callback: stores the widget's value as an intake variable."""
    profile.update({name: st.session_state[key]})


def save_percent(name: str, key: str) -> None:
    """Widget callback: stores a percentage widget's value as a fraction (18 -> 0.18)."""
    value = st.session_state[key]
    profile.update({name: None if value is None else value / 100})


def percent(name: str, label: str, help: str) -> None:
    """A percentage field bound to an intake variable stored as a fraction."""
    f = profile.field(name)
    stored = profile.get(name)
    st.number_input(label, min_value=float(f.minimum * 100), max_value=float(f.maximum * 100), step=1.0,
                    format="%.0f", value=None if stored is None else float(stored * 100), placeholder="Percent", help=help,
                    key=f"set-{name}", on_change=save_percent, args=(name, f"set-{name}"))
    if profile.error(name):
        st.error(profile.error(name))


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
missing = list(dict.fromkeys(NEEDED[m] for m in profile.missing_required() if m in NEEDED))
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

with section("Risk tolerance", "Two answers, each a direct measure of your risk aversion. "
                               "A third is asked only if they disagree."):
    a, b = st.columns(2)
    with a:
        percent("max_loss", "Largest loss in a bad year (%)",
                "In a really bad year (about 1 in 20), the largest fall in your savings you could live with.")
    with b:
        percent("certainty_equivalent", "Sure gain instead of the bet (%)",
                "A 50/50 bet: your savings rise 30% or fall 15%. The guaranteed gain you would take instead "
                "(negative if you would pay to avoid the bet).")
    status = profile.risk_status()
    with st.expander("Other ways to describe your risk tolerance (any of these count)",
                     expanded=status["answers_disagree"]):
        c, d = st.columns(2)
        with c:
            percent("target_return", "Return you're hoping for, per year (%)", "Higher hoped-for returns need more risk.")
            percent("stock_share", "Share you'd like in stocks (%)", "The rest would be in bonds and other assets.")
        with d:
            number("self_rating", "Your own rating, 1 (cautious) to 10 (aggressive)", placeholder="1-10")
            number("max_loss_dollars", "Largest loss in a bad year, in dollars", step=1000, placeholder="Dollars")
    tolerance = profile.risk_tolerance()
    with ui.card("tolerance"):
        if tolerance is not None:
            note = f"{tolerance:.1f} of 10"
        elif status["answers_disagree"]:
            note = "Your answers disagree: one more answer needed"
        else:
            note = f"{len(status['implied_tolerance_1_to_10'])} of 2 answers"
        ui.label("Your risk tolerance", note)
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
