"""Research: the written analysis of the portfolio and the evidence behind it: benchmark
backtests, crisis stress tests and sensitivity to Federal Reserve scenarios."""
import streamlit as st

from services.source import get_source
from ui import components as ui
from ui import format as fmt

source = get_source()

ui.page_header("Research", "The analysis behind the portfolio and the evidence that supports it.")

analysis_col, sources_col = ui.split("analysis")

with analysis_col:
    ui.label("Analysis")
    assessment = source.assessment()
    if assessment:
        ui.statement(assessment.headline, assessment.detail)
    else:
        ui.empty("No analysis yet.",
                 "A written account of the portfolio's positioning, its risks and the reasons for each "
                 "allocation will appear here. Every figure it quotes will come from the models.")

with sources_col, ui.card("sources"):
    ui.card_title("Sources")
    ui.table(["", ""], [["Fund data", "Bloomberg"],
                        ["Prices", "Yahoo Finance, adjusted"],
                        ["Macro series", "FRED"]], numeric={1}, empty="")

ui.gap(28)
ui.label("Evidence")
benchmarks, crises, rates = st.tabs(["Benchmarks", "Crisis tests", "Rate sensitivity"])


def _rows(df):
    """Formats a results table (fractions) for display, or no rows when there is none."""
    if df is None:
        return []
    return [[str(i)] + [fmt.pct(v) if isinstance(v, float) else str(v) for v in row]
            for i, row in zip(df.index, df.itertuples(index=False))]


with benchmarks:
    ui.note("Realized: walk-forward backtests from 2007, net of trading costs.")
    ui.table(["Strategy", "Annual return", "Volatility", "Sharpe ratio", "Max drawdown"],
             _rows(source.benchmark_comparison()), numeric={1, 2, 3, 4},
             empty="Compared with 60/40, equal weight, minimum variance and Markowitz once backtests are connected.")
with crises:
    ui.note("Realized: each strategy's loss through three market crises.")
    ui.table(["Strategy", "2008", "2020", "2022"], _rows(source.stress_tests()), numeric={1, 2, 3},
             empty="Losses through the 2008, 2020 and 2022 crises appear once backtests are connected.")
with rates:
    ui.note("Expected: estimated from each fund's sensitivity to rates, yields, inflation and unemployment.")
    ui.table(["Scenario", "Portfolio impact"], _rows(source.rate_sensitivity()), numeric={1},
             empty="The immediate effect of Federal Reserve scenarios appears once the macro model is connected.")
