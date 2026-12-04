"""Optimize: the efficient frontier, the current portfolio against the optimized one, downside
risk (VaR and expected shortfall), currency exposure, and the allocation changes. Everything here
is expected (a model estimate) except the historical risk figures, which replay real returns."""
import streamlit as st

from models.risk_measures import CONFIDENCES, HORIZONS as RISK_HORIZONS
from services import persist, profile
from services.source import RF_OVERRIDE, get_source
from ui import charts
from ui import components as ui
from ui import format as fmt
from ui.shell import page

source = get_source()
rf = source.risk_free()
result = source.optimization(profile.intake())

ui.page_header("Optimize", "Mean-variance optimization within your risk tolerance and constraints.")

# ---- The frontier: the centrepiece ----
RF_KEY = persist.wkey("opt-rf")
if RF_KEY not in st.session_state:
    st.session_state[RF_KEY] = round((rf.rate if rf else 0.0) * 100, 2)


def _set_rf():
    value = st.session_state.get(RF_KEY)
    if value is None or (rf and abs(value / 100 - rf.market_rate) < 1e-9):
        st.session_state.pop(RF_OVERRIDE, None)
    else:
        st.session_state[RF_OVERRIDE] = round(value / 100, 6)


def _use_market():
    st.session_state.pop(RF_OVERRIDE, None)
    st.session_state[RF_KEY] = round(rf.market_rate * 100, 2)


head, control = st.columns([1.4, 1], vertical_alignment="bottom")
with head:
    ui.label("Efficient frontier", "Expected")
with control, st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="bottom", key="opt-rf-row"):
    st.number_input("Risk-free rate (%)", min_value=0.0, max_value=15.0, step=0.25, format="%.2f", key=RF_KEY,
                    on_change=_set_rf, width=170,
                    help="Sets the risk-free line, the capital market line and every Sharpe ratio on this page. "
                         "The optimizer's choice of funds doesn't depend on it.")
    st.button("Use market rate", type="tertiary", on_click=_use_market, disabled=rf is None or not rf.overridden,
              key="opt-rf-reset")

ui.chart(charts.frontier(result.frontier) if result else None, height=470, key="frontier",
         empty="The frontier is traced from expected returns and the covariance matrix.",
         x_title="Volatility", y_title="Expected return")
if rf:
    when = rf.as_of.strftime("%b %-d, %Y") if rf.as_of else "date unknown"
    market = (f"Market rate <b>{fmt.pct(rf.market_rate, 2)}</b>: {rf.source}, {when}"
              + ("" if rf.live else " (saved data: the live rate couldn't be reached)"))
    used = f" · Using your rate of <b>{fmt.pct(rf.rate, 2)}</b>." if rf.overridden else "."
    st.html(f'<p class="source-line">{market}{used} The capital market line runs from the risk-free rate through '
            f'the tangency portfolio, the frontier portfolio with the best Sharpe ratio.</p>')

cur, opt = (result.current, result.optimized) if result else (None, None)
tan = result.frontier.tangency if result else None
ui.gap(12)
ui.stats([
    ui.Stat("Expected return", fmt.pct(opt and opt.expected_return), note=f"Current {fmt.pct(cur and cur.expected_return)}",
            basis="expected"),
    ui.Stat("Volatility", fmt.pct(opt and opt.volatility), note=f"Current {fmt.pct(cur and cur.volatility)}",
            basis="expected"),
    ui.Stat("Sharpe ratio", fmt.ratio(opt and opt.sharpe), note=f"at {fmt.pct(rf.rate if rf else None, 2)} risk-free",
            basis="expected"),
    ui.Stat("Max Sharpe", fmt.ratio(tan and tan.sharpe), note="the tangency portfolio", basis="expected"),
])

# ---- Downside risk, and the comparison ----
ui.gap(28)
risk_col, side_col = ui.split("optimize-risk")

with risk_col:
    with ui.card("downside"):
        ui.card_title("Downside risk", "Worst losses on bad days")
        with st.container(horizontal=True, key="opt-risk-controls"):
            conf = st.segmented_control("Confidence", CONFIDENCES, default=CONFIDENCES[0], required=True,
                                        format_func=lambda c: f"{c:.0%}", key="opt-confidence",
                                        label_visibility="collapsed")
            horizon = st.segmented_control("Horizon", list(RISK_HORIZONS), default="1 day", required=True,
                                           key="opt-horizon", label_visibility="collapsed")
        risk = source.risk_measures(conf, RISK_HORIZONS[horizon]) if result else None

        def cell(loss):
            return f"{fmt.pct(loss)} · {fmt.money(loss * risk.value)}" if risk else fmt.DASH

        ui.table(
            ["", "Current", "Optimized"],
            [["Value at risk (VaR)", cell(risk and risk.current.var), cell(risk and risk.optimized.var)],
             ["Expected shortfall (CVaR)", cell(risk and risk.current.es), cell(risk and risk.optimized.es)]],
            numeric={1, 2}, empty="",
        )
        if risk:
            p = 1 - conf
            ui.note(f"On {p:.0%} of {horizon.replace('1 ', '')}s the current portfolio would lose at least "
                    f"{fmt.money(risk.current.var * risk.value)} (the VaR); on those {horizon.replace('1 ', '')}s it "
                    f"loses {fmt.money(risk.current.es * risk.value)} on average (the expected shortfall).")
            ui.chart(charts.risk_histogram(risk), height=230, key="risk-hist")
            short = " Fewer than two years of shared history, so treat these with care." if risk.short_history else ""
            st.html(
                f'<p class="source-line">Historical simulation: today\'s weights applied to every fund\'s actual daily '
                f'returns, {risk.start:%b %Y} to {risk.end:%b %Y} ({risk.days:,} days){"" if risk.horizon_days == 1 else ", over overlapping 21-day periods"}.{short} '
                f'A normal-distribution estimate from the model gives VaR <b>{fmt.pct(risk.current.var_parametric)}</b> and '
                f'expected shortfall <b>{fmt.pct(risk.current.es_parametric)}</b> for the current portfolio '
                f'({fmt.pct(risk.optimized.var_parametric)} and {fmt.pct(risk.optimized.es_parametric)} optimized); '
                f'it understates losses when returns have fat tails.</p>')
        else:
            ui.note("The worst losses to expect on bad days, from your portfolio's real fund returns, appear once "
                    "your profile is complete.")

with side_col:
    with ui.card("compare"):
        ui.card_title("Current and optimized", "Expected")
        ui.table(
            ["", "Current", "Optimized"],
            [["Expected return", fmt.pct(cur and cur.expected_return), fmt.pct(opt and opt.expected_return)],
             ["Volatility", fmt.pct(cur and cur.volatility), fmt.pct(opt and opt.volatility)],
             ["Sharpe ratio", fmt.ratio(cur and cur.sharpe), fmt.ratio(opt and opt.sharpe)]],
            numeric={1, 2}, empty="",
        )
    with ui.card("inputs"):
        ui.card_title("Your inputs")
        tolerance = profile.risk_tolerance()
        esg = profile.get("esg_preference", "none")
        excluded = profile.get("excluded_categories", [])
        limit = profile.get("equity_limit")
        ui.table(
            ["", ""],
            [["Risk tolerance", f"{tolerance:.1f} of 10" if tolerance is not None else "Not set"],
             ["Maximum in stocks", fmt.pct(limit, 0) if limit is not None else "Set by your horizon"],
             ["ESG", profile.ESG_LABELS[esg]],
             ["Excluded", ", ".join(fmt.label(c) for c in excluded) or "None"]],
            numeric={1}, empty="",
        )
        ui.link("Edit in Settings", page("settings"), key="inputs", primary=False)

# ---- Currency ----
ui.gap(28)
fx = source.fx_exposure() if result else None
with ui.card("fx"):
    ui.card_title("Currency exposure", "For a U.S. (dollar) investor")
    ui.stats([
        ui.Stat("In foreign markets", fmt.pct(fx and fx.foreign_share, 0), note="share of the portfolio"),
        ui.Stat("Currency exposure", fmt.pct(fx and fx.currency_exposure, 0), note="moves like foreign cash"),
        ui.Stat("Optimal hedge ratio", fmt.pct(fx and fx.hedge_ratio, 0), note="minimum-variance", basis="expected"),
        ui.Stat("Volatility hedged", fmt.pct(fx and fx.volatility_min_variance),
                note=f"from {fmt.pct(fx and fx.volatility)} unhedged"),
    ])
    if fx:
        ui.gap(6)
        st.html('<ul class="explain">' + "".join(f"<li>{ui.escape(line)}</li>" for line in fx.explanation[1:]) +
                "<li>Hedging means selling foreign currency forward (or holding currency-hedged funds). It costs or earns "
                "roughly the gap between U.S. and foreign short-term rates, which isn't modelled here. For information: "
                "the portfolio itself holds no hedges.</li></ul>")
        st.html(f'<p class="source-line">{fx.explanation[0]} Foreign currencies measured by the Fed\'s broad dollar '
                f'index (FRED DTWEXBGS).</p>')
    else:
        ui.note("How much of the portfolio rides on foreign currencies, and how much to hedge, appears once your "
                "profile is complete.")

# ---- Allocation changes ----
ui.gap(28)
ui.label("Allocation changes", "Select a fund for its facts")
rows = []
if result:
    for ticker in result.target_weights.index.union(result.current_weights.index):
        now, target = result.current_weights.get(ticker, 0.0), result.target_weights.get(ticker, 0.0)
        rows.append((ticker, [fmt.pct(now), fmt.pct(target), fmt.pct(target - now, signed=True)]))
ui.fund_rows(["Fund", "Current", "Optimized", "Change"], rows, key="allocation", detail=source.fund_detail,
             numeric={1, 2, 3}, empty="Proposed weights appear after an optimization run.")
