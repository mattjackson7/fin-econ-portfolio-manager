"""Goals: what the client is investing for and when, and the projected growth toward it.
Goals are stored in the client's intake (services/profile.py); projections are expected values."""
from html import escape

import streamlit as st

from services import profile
from services.contracts import HORIZONS
from services.source import get_source
from ui import charts
from ui import components as ui
from ui import format as fmt

source = get_source()
intake = profile.intake()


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


ui.page_header("Goals", "What you are investing for, and when.")

growth_col, goals_col = ui.split("growth")

with growth_col:
    head, control = st.columns([1, 1], vertical_alignment="bottom")
    with head:
        ui.label("Projected growth", "Expected")
    with control, st.container(horizontal=True, horizontal_alignment="right"):
        years = st.segmented_control("Horizon", HORIZONS, default=10, required=True, key="horizon",
                                     format_func=lambda y: f"{y}Y", label_visibility="collapsed",
                                     persist_state="session")
    projection = source.projection(intake, years)
    ui.chart(charts.projection(projection) if projection else None, height=340,
             empty="The projected value and its likely range appear once the portfolio model is connected.")
    ui.gap(16)
    ui.stats([
        ui.Stat("Projected value", fmt.money(projection.median[-1]) if projection else None,
                note=f"In {years} years"),
        ui.Stat("Projected return", fmt.pct(projection.annual_return) if projection else None,
                note="Median, per year"),
        ui.Stat("Likely range", f"{fmt.compact_money(projection.lower[-1])}–{fmt.compact_money(projection.upper[-1])}"
                if projection else None, note=f"{projection.likelihood:.0%} of outcomes" if projection else None),
    ])

with goals_col, ui.card("goals"):
    ui.card_title("Your goals")
    goals = profile.goals()
    outlook = {o.name: o for o in source.goal_outlook(intake)}
    if not goals:
        ui.note("No goals yet. Add what this money is for: retirement, a home, education.")
    for i, g in enumerate(goals):
        when = (f"{fmt.money(g['amount'])}{' a month' if g['per_year'] == 12 else ' a year'} "
                f"from {g['start_age']:.0f} to {g['end_age']:.0f}" if g["end_age"]
                else f"{fmt.money(g['amount'])} at age {g['start_age']:.0f}")
        chance = outlook.get(g["name"])
        with st.container(key=f"goal-row-{i}"):
            text, remove = st.columns([4, 1], vertical_alignment="top")
            with text:
                st.html(f'<div class="goal"><div class="goal-name">{escape(g["name"])}</div>'
                        f'<div class="goal-when">{escape(when)}'
                        f'{"" if g["essential"] else " · nice-to-have"}</div>'
                        f'<div class="goal-odds">{fmt.pct(chance.probability, 0) + " on track" if chance else "Not yet projected"}</div></div>')
            with remove, st.container(horizontal=True, horizontal_alignment="right"):
                st.button("Remove", key=f"remove-goal-{i}", type="tertiary", on_click=profile.remove_goal, args=(i,),
                          help=f"Remove {g['name']}")
    if st.button("Add a goal", key="add-goal", type="secondary", icon=":material/add:"):
        add_goal()
