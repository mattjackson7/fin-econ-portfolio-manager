"""Optimize: the efficient frontier, the current portfolio against the optimized one, and the
allocation changes between them. All figures here are expected, not realized."""
import streamlit as st

from services import profile
from services.source import get_source
from ui import charts
from ui import components as ui
from ui import format as fmt
from ui.shell import page

source = get_source()
result = source.optimization(profile.intake())

ui.page_header("Optimize", "Mean-variance optimization within your risk tolerance and constraints.")

frontier_col, compare_col = ui.split("frontier")

with frontier_col:
    ui.label("Efficient frontier", "Expected")
    ui.chart(charts.frontier(result.frontier) if result else None, height=400,
             empty="The frontier is traced from expected returns and the covariance matrix.",
             x_title="Volatility", y_title="Expected return")

with compare_col:
    with ui.card("compare"):
        ui.card_title("Current and optimized", "Expected")
        cur, opt = (result.current, result.optimized) if result else (None, None)
        ui.table(
            ["", "Current", "Optimized"],
            [["Expected return", fmt.pct(cur and cur.expected_return), fmt.pct(opt and opt.expected_return)],
             ["Volatility", fmt.pct(cur and cur.volatility), fmt.pct(opt and opt.volatility)],
             ["Sharpe ratio", fmt.ratio(cur and cur.sharpe), fmt.ratio(opt and opt.sharpe)]],
            numeric={1, 2}, empty="",
        )
        st.button("Run optimization", type="primary", disabled=True, width="stretch",
                  help="Available once the optimizer is connected.")

    with ui.card("inputs"):
        ui.card_title("Your inputs")
        tolerance = profile.risk_tolerance()
        esg = profile.get("esg_preference", "none")
        excluded = profile.get("excluded_categories", [])
        ui.table(
            ["", ""],
            [["Risk tolerance", f"{tolerance:.1f} of 10" if tolerance is not None else "Not set"],
             ["ESG", profile.ESG_LABELS[esg]],
             ["Excluded", ", ".join(fmt.label(c) for c in excluded) or "None"]],
            numeric={1}, empty="",
        )
        ui.link("Edit in Settings", page("settings"), key="inputs", primary=False)

ui.gap(28)
ui.label("Allocation changes")
if result:
    rows = []
    for ticker in result.target_weights.index.union(result.current_weights.index):
        now, target = result.current_weights.get(ticker, 0.0), result.target_weights.get(ticker, 0.0)
        rows.append([ticker, fmt.pct(now), fmt.pct(target), fmt.pct(target - now, signed=True)])
else:
    rows = []
ui.table(["Fund", "Current", "Optimized", "Change"], rows, numeric={1, 2, 3},
         empty="Proposed weights appear after an optimization run.")
