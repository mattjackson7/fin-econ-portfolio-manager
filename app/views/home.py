"""Home: portfolio value, realized performance, allocation, the efficient frontier and a
short assessment of the portfolio."""
import streamlit as st

from services import profile
from services.contracts import PERIODS
from services.source import get_source
from ui import charts
from ui import components as ui
from ui import format as fmt
from ui.shell import page

source = get_source()

main, side = ui.split("home")

with main:
    figure, control = st.columns([1.15, 1], vertical_alignment="bottom")
    period = st.session_state.get("period", "YTD")
    value = source.value()
    with figure:
        ui.hero(
            f"Portfolio value · {fmt.money(value.invested)} invested Jan 2024" if value and value.invested
            else "Portfolio value",
            fmt.money(value.value) if value else None,
            change=fmt.pct(value.returns.get(period), signed=True) if value else None,
            period=period,
            empty="Your portfolio's value appears here once holdings are connected.",
            placeholder="$—",
        )
    with control, st.container(horizontal=True, horizontal_alignment="right"):
        st.segmented_control("Period", PERIODS, default="YTD", required=True, key="period",
                             label_visibility="collapsed", persist_state="session")

    history = source.performance(period)
    ui.chart(charts.performance(history) if history else None, height=380,
             empty="Realized returns for the selected period will be charted here.")

with side:
    with ui.card("allocation"):
        ui.card_title("Allocation")
        exposure = source.exposure("asset_class")
        ui.allocation(charts.allocation_slices(exposure) if exposure else None,
                      empty="Weights by asset class appear once there are holdings.")

    with ui.card("frontier"):
        ui.card_title("Efficient frontier", "Expected")
        frontier = source.frontier()
        ui.chart(charts.frontier(frontier, compact=True) if frontier else None, height=236,
                 empty="Drawn from expected returns and the covariance matrix.",
                 x_title="Volatility", y_title="Expected return")

ui.gap(12)
ui.divider()
ui.gap(8)

assessment = source.assessment()
missing = profile.missing_required()
problem = source.problem()
if assessment:
    headline, detail, action, target = assessment.headline, None, "See why", "portfolio"
elif problem:
    headline, detail, action, target = "No portfolio meets all of these answers.", problem, "Adjust your limits", "settings"
elif missing:
    headline = "Your investor profile comes first."
    detail = "Tell the Assistant your age and how much you have to invest, or fill in My Profile."
    action, target = "Complete your profile", "settings"
else:
    headline = "Your profile is complete."
    detail = None
    action, target = "See why", "portfolio"

text, act = ui.with_action("assessment")
with text:
    ui.label("Assessment")
    ui.statement(headline, detail)
with act, st.container(horizontal=True, horizontal_alignment="right"):
    ui.link(action, page(target), key="assessment")
