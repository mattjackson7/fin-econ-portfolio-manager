"""Portfolio: what is held, at what weight, how it has performed, and where the exposure lies. Below that,
why the model chose this portfolio (the chain of decisions from the client's answers) and what changed
since the last one."""
import streamlit as st

from models.portfolio import whole_percents
from services.contracts import PERIODS
from services.source import get_source
from ui import charts
from ui import components as ui
from ui import format as fmt
from ui.shell import page

source = get_source()
period = st.session_state.get("period", "YTD")

ui.page_header("Portfolio")

value = source.value()
# Return, risk and Sharpe over the account's whole life: over a month or a quarter they are noise.
realized = source.realized_stats("ALL")
ui.stats([
    ui.Stat("Market value", fmt.money(value.value) if value else None,
            note=f"From {fmt.money(value.invested)} in Jan 2024" if value and value.invested else None),
    ui.Stat("Return", fmt.pct(realized.annual_return, signed=True) if realized else None,
            note="A year, since Jan 2024"),
    ui.Stat("Volatility", fmt.pct(realized.volatility) if realized else None, note="A year, since Jan 2024"),
    ui.Stat("Sharpe ratio", fmt.ratio(realized.sharpe) if realized else None, note="Since Jan 2024"),
])

ui.gap(28)
head, control = st.columns([1, 1], vertical_alignment="bottom")
with head:
    ui.label("Performance", "vs 60/40")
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

# ---- Why this portfolio (expected: the model's target) ----
ui.gap(36)
ui.divider()
ui.gap(8)

trail = source.decision_trail()
problem = source.problem()
if problem:
    ui.empty("No portfolio could be built from these answers.", problem)
elif trail is None:
    ui.empty("Every decision behind the portfolio appears here once your profile is complete.", "")
    ui.link("Complete your profile", page("settings"),
            key="why-profile", primary=False)
else:
    if trail.changes and trail.mix_before is not None:
        before = {s.label: s.weight for s in trail.mix_before}
        after = {s.label: s.weight for s in trail.mix}
        names = [b for b in ("equity", "bonds", "real_assets", "crypto") if before.get(b, 0) or after.get(b, 0)]
        was, now = whole_percents(before), whole_percents(after)  # each adds up to 100
        ui.changes([(fmt.label(b), f"{was.get(b, 0)}%", f"{now.get(b, 0)}%") for b in names],
                   [(c.step, c.before or "not applied", c.after or "no longer applies", "") for c in trail.changes])
    head, toggle = st.columns([3, 1], vertical_alignment="bottom")
    with head:
        ui.label("Why this portfolio")
    with toggle, st.container(horizontal=True, horizontal_alignment="right"):
        formulas = st.toggle("Show formulas", key="why-formulas")
    ui.steps([(s.step, s.value, s.detail, s.formula if formulas else None) for s in trail.steps])
    if trail.unused:
        ui.gap(10)
        ui.label("Recorded, but they don't change the mix")
        st.html('<ul class="unused">' + "".join(f"<li>{ui.escape(u)}</li>" for u in trail.unused) + "</ul>")
