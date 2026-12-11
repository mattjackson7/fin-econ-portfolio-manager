"""My Profile: the investor's details, goals, risk tolerance and portfolio constraints.

Every field is a variable from models/intake.py and is saved through it as soon as it changes,
so the limits, choices and validation are the model's own.
"""
from html import escape

import streamlit as st

from models import personal, risk
from models.intake import account_check
from services import persist, profile
from services.source import get_source
from ui import components as ui
from ui import format as fmt

NEEDED = {"age": "your age", "investable_assets": "the amount to invest"}
BET_LABELS = {"always_sure": "Always the sure thing", "usually_sure": "Usually the sure thing", "either": "Either",
              "usually_bet": "Usually the risky one", "always_bet": "Always the risky one"}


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


@st.dialog("Add a goal")
def add_goal():
    """A form for one goal, in the intake's terms (amount in today's dollars, timing by age)."""
    name = st.text_input("Name", placeholder="Retirement, a home, education")
    kind = st.segmented_control("Kind", ["One payment", "Regular income"], default="One payment",
                                required=True, key="words-goal-kind")
    income = kind == "Regular income"
    age = profile.get("age")
    first, second = st.columns(2)
    with first:
        amount = st.number_input("Amount per payment" if income else "Amount", min_value=0, step=1000,
                                 value=None, placeholder="Today's dollars")
    with second:
        start = st.number_input("From age" if income else "At age", min_value=age or 18, max_value=110,
                                step=1, value=None, placeholder="Age")
    end, per_year = None, 1
    if income:
        first, second = st.columns(2)
        with first:
            end = st.number_input("Until age", min_value=(start or age or 18) + 1, max_value=120, step=1,
                                  value=None, placeholder="Age")
        with second:
            per_year = 12 if st.segmented_control("Paid", ["Yearly", "Monthly"], default="Yearly", required=True,
                                                  key="words-goal-freq") == "Monthly" else 1
    essential = st.toggle("Must-have", value=True, help="Must-have goals are protected first; "
                          "nice-to-have goals can take more risk.")
    ui.gap(4)
    if st.button("Add goal", type="primary", width="stretch"):
        errors = profile.add_goal({"name": name.strip(), "amount": amount or 0, "start_age": start,
                                   "end_age": end if income else None, "per_year": per_year,
                                   "essential": essential})
        if errors:
            st.error(errors[0].partition(": ")[2].capitalize())
        else:
            st.rerun()


def section(title: str, intro: str):
    """A settings section: title and intro on the left, fields on the right."""
    side, body = st.columns([1, 2.1], gap="large")
    with side:
        st.html(f'<div class="settings-head"><h2>{title}</h2>{f"<p>{intro}</p>" if intro else ""}</div>')
    return body


ui.page_header("My Profile")
missing = list(dict.fromkeys(NEEDED[m] for m in profile.missing_required() if m in NEEDED))
ui.note("Still needed before a portfolio can be built: " + ", ".join(missing) + "." if missing
        else "Enough to build your portfolio. Anything left blank uses a stated default.")
ui.gap(16)

with section("About you", ""):
    a, b = st.columns(2)
    with a:
        number("age", "Age", placeholder="Years")
        number("annual_savings", "Added each year", step=1000, placeholder="Dollars")
        number("emergency_fund", "Needed at short notice", step=1000, placeholder="Dollars")
    with b:
        number("investable_assets", "Investable assets", step=1000, placeholder="Dollars")
        number("savings_until_age", "Adding savings until age", placeholder="Age")

ui.divider()

with section("Goals", "What the money is for."):
    goals = profile.goals()
    outlook = {o.name: o for o in get_source().goal_outlook(profile.intake())}
    if not goals:
        ui.note("None yet: the money is assumed to be for retirement at 65.")
    for i, g in enumerate(goals):
        when = (f"{fmt.money(g['amount'])}{' a month' if g['per_year'] == 12 else ' a year'} "
                f"from {g['start_age']:.0f} to {g['end_age']:.0f}" if g["end_age"]
                else f"{fmt.money(g['amount'])} at age {g['start_age']:.0f}")
        chance = outlook.get(g["name"])
        with st.container(key=f"goal-row-{i}"):
            text, remove = st.columns([4, 1], vertical_alignment="top")
            with text:
                st.html(f'<div class="goal"><div class="goal-name">{escape(g["name"])}</div>'
                        f'<div class="goal-when">{escape(when)}{"" if g["essential"] else " · nice-to-have"}</div>'
                        + (f'<div class="goal-odds">{fmt.pct(chance.probability, 0)} on track</div>' if chance else "")
                        + "</div>")
            with remove, st.container(horizontal=True, horizontal_alignment="right"):
                st.button("Remove", key=f"remove-goal-{i}", type="tertiary", on_click=profile.remove_goal, args=(i,),
                          help=f"Remove {g['name']}")
    if st.button("Add a goal", key="add-goal", type="secondary", icon=":material/add:"):
        add_goal()

ui.divider()

with section("Risk tolerance", "Willingness to take risk."):
    a, b = st.columns(2)
    with a:
        percent("max_loss", "Largest loss in a bad year (%)",
                "In a really bad year (about 1 in 20), the largest fall in your savings you could live with.")
    with b:
        percent("certainty_equivalent", "Smallest sure gain you'd take instead of the bet (%)",
                "A 50/50 bet: your savings rise 30% or fall 15% (on average +7.5%). The smallest guaranteed gain you "
                "would accept instead, the point where you can't choose (negative if you would pay to avoid the bet). "
                "If you only know which you'd pick, use 'Sure gain or the bet?' below.")
    with st.expander("Other ways to describe your risk tolerance (any of these count)"):
        c, d = st.columns(2)
        with c:
            percent("target_return", "Return you're hoping for, per year (%)", "Higher hoped-for returns need more risk.")
            percent("stock_share", "Share you'd like in stocks (%)", "The rest would be in bonds and other assets.")
        with d:
            number("self_rating", "Your own rating, 1 (cautious) to 10 (aggressive)", placeholder="1-10")
            number("max_loss_dollars", "Largest loss in a bad year, in dollars", step=1000, placeholder="Dollars")
        choices = tuple(risk.BET_PREFERENCES)
        st.selectbox("Sure gain or the bet? Offered a sure, smaller gain or a riskier chance at a bigger one, you "
                     "usually pick…", choices, format_func=BET_LABELS.get,
                     index=None if profile.get("bet_preference") is None else choices.index(profile.get("bet_preference")),
                     placeholder="Not set", key=persist.wkey("set-bet_preference"), on_change=save,
                     args=("bet_preference", persist.wkey("set-bet_preference")))
    tolerance = profile.risk_tolerance()
    with ui.card("tolerance"):
        note = f"{tolerance:.1f} of 10" if tolerance is not None else "Not given: average (5.5) assumed"
        ui.label("Your risk tolerance", note)
        ui.meter(tolerance)

ui.divider()

with section("Constraints", "Hard limits on the optimizer."):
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


with section("Personal details", "Optional."):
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


with section("Your data", "Saved in this browser only."):
    if st.button("Reset everything", key="reset-all", type="secondary", icon=":material/restart_alt:"):
        confirm_reset()
