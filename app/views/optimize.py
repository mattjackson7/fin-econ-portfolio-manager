"""Optimize: the efficient frontier with the client's current and optimized portfolios, and downside risk
(VaR and expected shortfall). The frontier figures are model estimates; the risk figures replay real returns."""
import streamlit as st

from models.risk_measures import CONFIDENCES, HORIZONS as RISK_HORIZONS
from services import persist, profile
from services.source import RF_OVERRIDE, get_source
from ui import charts
from ui import components as ui
from ui import format as fmt

source = get_source()
rf = source.risk_free()
result = source.optimization(profile.intake())

ui.page_header("Optimize")

# ---- The frontier ----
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
    ui.label("Efficient frontier")
with control, st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="bottom", key="opt-rf-row"):
    st.number_input("Risk-free rate (%)", min_value=0.0, max_value=15.0, step=0.25, format="%.2f", key=RF_KEY,
                    on_change=_set_rf, width=170,
                    help="Moves the capital market line and the Sharpe ratios. The portfolio itself doesn't depend on it.")
    st.button("Use market rate", type="tertiary", on_click=_use_market, disabled=rf is None or not rf.overridden,
              key="opt-rf-reset")

ui.chart(charts.frontier(result.frontier) if result else None, height=470, key="frontier",
         empty="Your efficient frontier appears once your profile is complete.",
         x_title="Volatility", y_title="Expected return")
if rf:
    when = rf.as_of.strftime("%b %-d, %Y") if rf.as_of else ""
    source_name = "3-month T-bill (FRED)" if rf.live else "Fed funds rate (saved)"
    used = f" Using your rate of {fmt.pct(rf.rate, 2)}." if rf.overridden else ""
    st.html(f'<p class="source-line">Market risk-free rate {fmt.pct(rf.market_rate, 2)}: {source_name}, {when}.{used}</p>')

# Where the optimized portfolio sits against the CML, in the textbook's terms (two-fund separation).
c = result.frontier.placement if result else None
if c is not None:
    if c.beyond:
        line = (f"Riskier than the tangency portfolio. Your risk aversion (λ = {c.risk_aversion:.2f}) calls for "
                f"y* = {c.y_star:.0%} in it, which would mean borrowing {max(c.y_star - 1, 0):.0%} to stay on the CML. "
                f"Clients can't borrow, so the optimizer moves up the frontier instead: Sharpe ratio "
                f"{c.sharpe:.3f} against the maximum {c.tangency_sharpe:.3f}.")
    elif c.on_cml:
        line = (f"On the CML: the same risk and return as {c.y:.0%} in the tangency portfolio and {1 - c.y:.0%} in "
                f"T-bills, so the same Sharpe ratio as the tangency. Risk aversion sets the share: "
                f"y* = (E[r_T] − r_f) ÷ (λσ_T²) = {c.y_star:.0%}, with λ = {c.risk_aversion:.2f}.")
    else:
        line = (f"Below the CML at this rate: Sharpe ratio {c.sharpe:.2f} against the tangency's "
                f"{c.tangency_sharpe:.2f}." + (" The portfolio itself is built at the market rate." if rf and rf.overridden
                                               else ""))
    ui.note(line)

cur, opt = (result.current, result.optimized) if result else (None, None)
tan = result.frontier.tangency if result else None
ui.gap(12)
ui.stats([
    ui.Stat("Expected return", fmt.pct(opt and opt.expected_return), note=f"Current {fmt.pct(cur and cur.expected_return)}"),
    ui.Stat("Volatility", fmt.pct(opt and opt.volatility), note=f"Current {fmt.pct(cur and cur.volatility)}"),
    ui.Stat("Sharpe ratio", fmt.ratio(opt and opt.sharpe), note=f"Current {fmt.ratio(cur and cur.sharpe)}"),
    ui.Stat("Max Sharpe", fmt.ratio(tan and tan.sharpe), note="Tangency portfolio"),
])

# ---- Downside risk ----
ui.gap(28)
with ui.card("downside"):
    ui.card_title("Downside risk")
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
        ui.chart(charts.risk_histogram(risk), height=230, key="risk-hist")
        st.html(f'<p class="source-line">Today\'s weights applied to real daily returns, {risk.start:%b %Y} to '
                f'{risk.end:%b %Y}.</p>')
    else:
        ui.note("Appears once your profile is complete.")
