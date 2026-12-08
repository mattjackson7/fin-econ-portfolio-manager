"""Settings: the investor's profile, risk tolerance and portfolio constraints.

Every field is a variable from models/intake.py and is saved through it as soon as it changes,
so the limits, choices and validation are the model's own.
"""
import streamlit as st

from models import personal
from models.intake import account_check
from services import persist, profile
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
                    key=persist.wkey(f"set-{name}"), on_change=save_percent, args=(name, persist.wkey(f"set-{name}")))
    if profile.error(name):
        st.error(profile.error(name))


def number(name: str, label: str, step: int = 1, placeholder: str | None = None) -> None:
    """A number field bound to an intake variable, using the variable's own limits."""
    f = profile.field(name)
    stored = profile.get(name)  # the intake keeps dollars as floats; whole dollars are shown
    st.number_input(label, min_value=int(f.minimum) if f.minimum is not None else None,
                    max_value=int(f.maximum) if f.maximum is not None else None, step=step,
                    value=None if stored is None else int(round(stored)), placeholder=placeholder,
                    key=persist.wkey(f"set-{name}"),
                    on_change=save, args=(name, persist.wkey(f"set-{name}")))
    if profile.error(name):
        st.error(profile.error(name))


def choice(name: str, label: str, labels: dict, help: str | None = None) -> None:
    """A segmented choice bound to an optional intake variable; clicking the selected option again
    clears it (back to "not given")."""
    st.segmented_control(label, tuple(labels), format_func=labels.get, default=profile.get(name), help=help,
                         key=persist.wkey(f"set-{name}"), on_change=save, args=(name, persist.wkey(f"set-{name}")))
    if profile.error(name):
        st.error(profile.error(name))


def save_outside(kind: str, key: str) -> None:
    """Widget callback: stores one kind of outside asset (blank or 0 removes it)."""
    held = dict(profile.get("outside_assets", {}))
    value = st.session_state[key]
    if value:
        held[kind] = value
    else:
        held.pop(kind, None)
    profile.update({"outside_assets": held or None})


def section(title: str, intro: str):
    """A settings section: title and intro on the left, fields on the right."""
    side, body = st.columns([1, 2.1], gap="large")
    with side:
        st.html(f'<div class="settings-head"><h2>{title}</h2><p>{intro}</p></div>')
    return body


ui.page_header("Settings", "Your answers shape every portfolio the manager builds. "
                           "They are saved in this browser, so they're still here when you come back.")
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
                         default=profile.get("esg_preference", "none"), required=True, key=persist.wkey("words-esg"),
                         on_change=save, args=("esg_preference", persist.wkey("words-esg")))
    ui.gap(4)
    limit_col, _ = st.columns(2)
    with limit_col:
        percent("equity_limit", "Maximum in stocks (%)",
                "Optional. The most the optimizer may put in stocks, up to 100%. Leave blank to let your horizon "
                "decide (20% for money needed now, rising to 100% for money needed in 30+ years). This is a "
                "limit, not a target: your risk tolerance decides how much is actually held.")
    st.multiselect("Investments to avoid", profile.CATEGORIES, format_func=fmt.label,
                   default=profile.get("excluded_categories", []), placeholder="None",
                   key=persist.wkey("set-excluded"), on_change=save, args=("excluded_categories", persist.wkey("set-excluded")))

ui.divider()


with section("Personal details", "All optional. Each one tailors the plan a little; leave any blank and the "
                                 "portfolio is built exactly as it would be without it."):
    a, b = st.columns(2)
    with a:
        st.selectbox("Account type", tuple(personal.ACCOUNT_TYPES), format_func=lambda k: personal.ACCOUNT_TYPES[k][0].upper()
                     + personal.ACCOUNT_TYPES[k][1:], index=None if profile.get("account_type") is None
                     else tuple(personal.ACCOUNT_TYPES).index(profile.get("account_type")), placeholder="Not set",
                     key=persist.wkey("set-account_type"), on_change=save,
                     args=("account_type", persist.wkey("set-account_type")),
                     help="Used to check your yearly savings against the account's contribution limit.")
        number("annual_income", "Earned income per year", step=1000, placeholder="Dollars (for RRSP / Roth limits)")
        number("contribution_room", "Contribution room left, if known", step=500, placeholder="Dollars")
    with b:
        number("dependents", "People who depend on you", placeholder="Number")
        number("dependent_support", "Paid for them from this account, per year", step=1000, placeholder="Dollars")
        number("dependent_support_years", "For how many more years", placeholder=f"Years (default {personal.DEFAULT_SUPPORT_YEARS})")
    check = account_check(profile.intake())
    if check:
        ui.note(" ".join([check["message"], *check["notes"]]))
    ui.gap(4)
    c, d = st.columns(2)
    with c:
        choice("short_term_withdrawals", "Using this money for expenses in the next 36 months?", {True: "Yes", False: "No"},
               help="Money you'll take out soon is held in bonds, so a crash never forces selling stocks.")
        number("short_term_amount", "Roughly how much over those 36 months", step=1000, placeholder="Dollars")
    with d:
        choice("risk_capacity", "Capacity for loss", {"low": "Low", "medium": "Medium", "high": "High"},
               help="Apart from how you feel about risk: how much loss you could endure without it changing your life "
                    "(job security, other savings, how soon you need the money). The risk used is the lower of the two.")
        choice("reinvest_dividends", "Dividends", {True: "Reinvest", False: "Pay out to me"},
               help="Reinvested unless you choose otherwise. Paying them out doesn't change the mix; projections "
                    "then assume that income leaves the account.")
    held = profile.get("outside_assets", {})
    with st.expander("What you own outside this account (and other debts)", expanded=bool(held)):
        cols = st.columns(2)
        for i, (kind, (label, *_rest)) in enumerate(personal.OUTSIDE_KINDS.items()):
            with cols[i % 2]:
                k = persist.wkey(f"set-outside-{kind}")
                st.number_input(label, min_value=0, step=1000, value=int(held[kind]) if kind in held else None,
                                placeholder="Dollars", key=k, on_change=save_outside, args=(kind, k))
        if profile.error("outside_assets"):
            st.error(profile.error("outside_assets"))

ui.divider()


@st.dialog("Reset everything?")
def confirm_reset():
    """Asks before forgetting the client's answers, goals, chat and preferences."""
    ui.note("This clears your answers, goals, the assistant conversation and your preferences, here and in "
            "this browser's saved copy. It can't be undone.")
    ui.gap(4)
    keep, clear = st.columns(2)
    with keep:
        if st.button("Keep my setup", width="stretch"):
            st.rerun()
    with clear:
        if st.button("Reset everything", type="primary", width="stretch", on_click=persist.reset):
            st.rerun()


with section("Your data", "Saved in this browser only. Start again from a blank profile at any time."):
    if st.button("Reset everything", key="reset-all", type="secondary", icon=":material/restart_alt:"):
        confirm_reset()
