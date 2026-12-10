"""Portfolio: why the model chose this portfolio (the chain of decisions from the client's answers, and
what changed since the last one), then what is held, how it has performed, and where the exposure lies."""
import streamlit as st

from services import profile
from services.contracts import PERIODS, Exposure
from services.source import get_source
from ui import charts
from ui import components as ui
from ui import format as fmt
from ui.shell import page

source = get_source()
period = st.session_state.get("period", "YTD")

ui.page_header("Portfolio", "Why the model chose this portfolio, step by step from your answers. Then what you "
                            "hold today, how it has performed and where your exposure lies.")

# ---- Why this portfolio (expected: the model's target) ----
trail = source.decision_trail()
problem = source.problem()
if problem:
    ui.empty("No portfolio could be built from these answers.", problem)
elif trail is None:
    ui.empty("Your portfolio's reasoning appears here.",
             "Once your profile is complete, every decision from your answers to the final mix is shown here, "
             "with the rule and the formula behind it.")
    ui.link("Complete your profile", page("settings" if profile.missing_required() != ["goals"] else "goals"),
            key="why-profile", primary=False)
else:
    if trail.changes and trail.mix_before is not None:
        before = {s.label: s.weight for s in trail.mix_before}
        after = {s.label: s.weight for s in trail.mix}
        names = [b for b in ("equity", "bonds", "real_assets", "crypto") if before.get(b, 0) or after.get(b, 0)]
        ui.changes([(fmt.label(b), fmt.pct(before.get(b, 0.0), 0), fmt.pct(after.get(b, 0.0), 0)) for b in names],
                   [(c.step, c.before or "not applied", c.after or "no longer applies", c.detail) for c in trail.changes])
    why_col, mix_col = ui.split("why")
    with why_col:
        ui.label("Why this portfolio", "Each decision, in order, from your answers")
        ui.steps([(s.step, s.value, s.detail, s.formula) for s in trail.steps])
        if trail.unused:
            ui.gap(10)
            ui.label("Recorded, but they don't change the mix")
            st.html('<ul class="unused">' + "".join(f"<li>{ui.escape(u)}</li>" for u in trail.unused) + "</ul>")
    with mix_col, ui.card("target"):
        ui.card_title("Target mix", "Expected")
        ui.allocation(charts.allocation_slices(Exposure(by="asset_class", slices=trail.mix)), empty="")
        ui.gap(8)
        ui.fund_rows(["Fund", "Target"], [(t, [fmt.pct(w)]) for t, _, w in trail.top], key="target",
                     detail=source.fund_detail, numeric={1}, widths=[1.2, 0.8], empty="")
        ui.note("The model's target today. Holdings below drift from it between reviews; the Trade page lists "
                "the trades that bring them back.")

ui.gap(36)
ui.divider()
ui.gap(8)
ui.label("What you hold", "Every figure from here down is realized")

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
