"""Portfolio: what is held, at what weight, how it has performed, and where the exposure lies."""
import streamlit as st

from services.contracts import PERIODS
from services.source import get_source
from ui import charts
from ui import components as ui
from ui import format as fmt

source = get_source()
period = st.session_state.get("period", "YTD")

ui.page_header("Portfolio", "What you hold, how it has performed, and where your exposure lies. "
                            "Every figure here is realized.")

value = source.value()
realized = source.realized_stats(period)
ui.stats([
    ui.Stat("Market value", fmt.money(value.value) if value else None),
    ui.Stat("Return", fmt.pct(realized.annual_return, signed=True) if realized else None,
            note="Annualized"),
    ui.Stat("Volatility", fmt.pct(realized.volatility) if realized else None, note="Annualized"),
    ui.Stat("Sharpe ratio", fmt.ratio(realized.sharpe) if realized else None),
])

ui.gap(28)
head, control = st.columns([1, 1], vertical_alignment="bottom")
with head:
    ui.label("Performance", "Against the 60/40 benchmark")
with control, st.container(horizontal=True, horizontal_alignment="right"):
    st.segmented_control("Period", PERIODS, default="YTD", required=True, key="period",
                         label_visibility="collapsed", persist_state="session")
history = source.performance(period)
ui.chart(charts.performance(history) if history else None, height=300,
         empty="Realized returns, beside the benchmark, appear once holdings are connected.")

ui.gap(28)
holdings_col, exposure_col = ui.split("holdings")

with holdings_col:
    ui.label("Holdings")
    holdings = source.holdings()
    ui.fund_rows(
        ["Fund", "Name", "Asset class", "Weight", "Value", "Return"],
        [(h.ticker, [h.name, fmt.label(h.asset_class), fmt.pct(h.weight), fmt.money(h.value),
                     fmt.pct(h.realized_return, signed=True)]) for h in holdings],
        key="holdings", detail=source.fund_detail, numeric={3, 4, 5}, widths=[0.9, 2.4, 1.1, 0.8, 1.0, 0.8],
        empty="No holdings yet.",
    )

with exposure_col, ui.card("exposure"):
    ui.card_title("Exposure")
    tabs = st.tabs(["Asset class", "Category"])
    for tab, by in zip(tabs, ("asset_class", "category")):
        with tab:
            exposure = source.exposure(by)
            if exposure:
                ui.allocation(charts.allocation_slices(exposure), empty="")
            else:
                ui.note(f"Weights by {'asset class' if by == 'asset_class' else 'fund category'} "
                        "appear once there are holdings.")
