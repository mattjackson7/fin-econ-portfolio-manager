"""Plotly figures for the dashboard, built only from the contracts in services/contracts.py.

One visual rule runs through all of them: realized history is a solid forest line; a
projection forward in time is a dashed line inside a soft band; and charts whose axes are
themselves estimates (the frontier) say "Expected" in their heading. An estimate is never drawn
the way history is. Draw them with ui.components.chart(fig).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from services.contracts import EfficientFrontier, Exposure, GrowthProjection, PerformanceHistory, RiskMeasures, ScenarioOutcome
from ui import format as fmt
from ui.tokens import (
    BENCHMARK_LINE, COLOR, EXPECTED_BAND, EXPECTED_LINE, FONT, GAIN, LOSS, REALIZED_LINE, REFERENCE_LINE,
    RISK_FREE_LINE, SERIES,
)

_AXIS = dict(
    showline=False, zeroline=False, ticks="", showgrid=False, automargin=True, ticklabelstandoff=8,
    tickfont=dict(family=FONT["sans"], size=12, color=COLOR["ink-3"]),
    title=dict(font=dict(family=FONT["sans"], size=11, color=COLOR["ink-3"])),
)


def _layout(**overrides) -> go.Layout:
    base = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT["sans"], size=13, color=COLOR["ink-2"]),
        margin=dict(l=0, r=12, t=8, b=0), showlegend=False,
        hovermode="x unified", dragmode=False,
        hoverlabel=dict(bgcolor=COLOR["surface"], bordercolor=COLOR["rule"],
                        font=dict(family=FONT["sans"], size=13, color=COLOR["ink"])),
        xaxis=dict(_AXIS), yaxis=dict(_AXIS, showgrid=True, gridcolor=COLOR["rule"], gridwidth=1),
    )
    base.update(overrides)
    return go.Layout(**base)


def performance(history: PerformanceHistory) -> go.Figure:
    """Realized cumulative return: a solid line over a soft fill, the benchmark faint beside it."""
    s = history.cumulative
    fig = go.Figure(layout=_layout())
    if history.benchmark is not None:
        fig.add_scatter(x=history.benchmark.index, y=history.benchmark, mode="lines",
                        line=BENCHMARK_LINE, name=history.benchmark_name or "Benchmark",
                        hovertemplate="%{y:+.1%}<extra>%{fullData.name}</extra>")
    fig.add_scatter(x=s.index, y=s, mode="lines", line=REALIZED_LINE, name="Portfolio", fill="tozeroy",
                    fillgradient=dict(type="vertical", colorscale=[[0, "rgba(23, 74, 51, 0)"],
                                                                    [1, "rgba(23, 74, 51, 0.11)"]]),
                    hovertemplate="%{y:+.1%}<extra>Portfolio</extra>")
    fig.add_scatter(x=[s.index[-1]], y=[s.iloc[-1]], mode="markers", hoverinfo="skip",
                    marker=dict(size=9, color=COLOR["forest"], line=dict(width=2.5, color=COLOR["canvas"])))
    fig.add_hline(y=0, line=dict(color=COLOR["rule-strong"], width=1))
    fig.update_yaxes(tickformat="+.0%", side="left", nticks=6)
    fig.update_xaxes(tickformat="%b", hoverformat="%b %-d, %Y")
    return fig


def _legend(**kw) -> dict:
    return dict(orientation="h", x=0, xanchor="left", y=1.02, yanchor="bottom", bgcolor="rgba(0,0,0,0)",
                font=dict(size=12, color=COLOR["ink-2"]), itemclick=False, itemdoubleclick=False, **kw)


def _label(fig, x, y, text, *, xshift=0, yshift=0, xanchor="left", yanchor="middle", size=12.5, color=None):
    """A direct label beside a mark, in ink (never the series colour)."""
    fig.add_annotation(x=x, y=y, text=text, showarrow=False, xshift=xshift, yshift=yshift, xanchor=xanchor,
                       yanchor=yanchor, font=dict(size=size, color=color or COLOR["ink"]))


# Marker identity by shape as well as fill, so no point relies on colour alone.
_POINTS = {
    "Optimized": dict(symbol="circle", size=13, color=COLOR["forest"], line=dict(width=2, color=COLOR["surface"])),
    "Current": dict(symbol="circle", size=13, color=COLOR["surface"], line=dict(width=2.5, color=COLOR["forest"])),
    "Tangency": dict(symbol="diamond", size=12, color=COLOR["ink-2"], line=dict(width=2, color=COLOR["surface"])),
    "Min variance": dict(symbol="square", size=10, color=COLOR["ink-2"], line=dict(width=2, color=COLOR["surface"])),
}


def _split_words(f: EfficientFrontier) -> str | None:
    """The optimized portfolio against the CML, in a few words for its label (None if nothing to add)."""
    c = f.placement
    if c is None:
        return None
    if c.beyond:
        return "beyond tangency, no borrowing"
    if c.on_cml:
        return f"= {c.y:.0%} tangency + {1 - c.y:.0%} T-bills"
    return None


def frontier(f: EfficientFrontier, compact: bool = False) -> go.Figure:
    """The textbook picture, every line and point labelled on the chart (no legend): the efficient frontier
    of risky assets; each eligible fund as a faint dot; the risk-free rate (T-bills); the capital market
    line from it through the tangency portfolio (solid where it can be held: tangency plus T-bills; dashed
    beyond, where it needs borrowing); and the minimum-variance, tangency, current and optimized portfolios,
    the optimized one labelled with its tangency/T-bill split when it sits on the CML. compact (the Home card)
    keeps the frontier, the CML and the current and optimized portfolios, without labels."""
    fig = go.Figure(layout=_layout(hovermode="closest", showlegend=False, margin=dict(l=0, r=16, t=8, b=0)))
    vol, ret = np.array(f.volatility), np.array(f.expected_return)
    marks = [p for p in (f.current, f.optimal, f.tangency, f.min_variance) if p is not None]
    x_max = max([vol.max()] + [p.volatility for p in marks]) * 1.22
    rf = f.risk_free_rate
    funds = [] if compact else [p for p in f.funds if p.volatility <= x_max]
    ys = list(ret) + [p.expected_return for p in marks] + [p.expected_return for p in funds] + ([rf] if rf is not None else [])
    y_lo, y_hi = min(ys), max(ys)
    pad = (y_hi - y_lo) * 0.08 or 0.01
    top = y_hi + (pad if compact else 2.5 * pad)  # room above the lines for their labels
    small, quiet = 11.5, COLOR["ink-3"]
    cml = {"color": COLOR["ink-2"], "width": 1.5}

    if funds:
        fig.add_scatter(x=[p.volatility for p in funds], y=[p.expected_return for p in funds], mode="markers",
                        name="Funds", text=[p.ticker for p in funds],
                        marker=dict(size=7, color=COLOR["ink-4"], opacity=0.55, line=dict(width=1, color=COLOR["surface"])),
                        hovertemplate="<b>%{text}</b><br>Volatility %{x:.1%}<br>Expected return %{y:.1%}<extra></extra>")
        far = max(funds, key=lambda p: p.volatility)
        _label(fig, far.volatility, far.expected_return, "ETFs", xshift=-8, xanchor="right", yanchor="bottom",
               yshift=4, size=small, color=quiet)
    t = f.tangency
    if rf is not None:
        if not compact:
            fig.add_scatter(x=[0, x_max], y=[rf, rf], mode="lines", line=RISK_FREE_LINE, hoverinfo="skip")
            _label(fig, x_max, rf, f"Risk-free (T-bills) {fmt.pct(rf)}", xanchor="right", yanchor="top", yshift=-3,
                   size=small, color=quiet)
        if t is not None and t.volatility > 0:
            slope = (t.expected_return - rf) / t.volatility
            x_end = min(x_max, (y_hi - rf) / slope) if slope > 0 else x_max
            # From the risk-free rate to the tangency: T-bills plus the tangency portfolio (lending). Beyond: borrowing.
            fig.add_scatter(x=[0, t.volatility], y=[rf, t.expected_return], mode="lines", line=cml,
                            hovertemplate="Capital market line<br>Volatility %{x:.1%}<br>Expected return %{y:.1%}"
                                          "<extra></extra>")
            if x_end > t.volatility:
                fig.add_scatter(x=[t.volatility, x_end], y=[t.expected_return, rf + slope * x_end], mode="lines",
                                line={**cml, "dash": "6px,4px"}, opacity=0.6, hoverinfo="skip")
            if not compact:
                # Labels sit above the line and run to the left, where the line is lower, so they never cross it.
                x_mid = t.volatility * 0.4
                _label(fig, x_mid, rf + slope * x_mid, "Capital market line", xshift=-4, xanchor="right",
                       yanchor="bottom", yshift=8, size=small, color=COLOR["ink-2"])
                if x_end > t.volatility * 1.15:
                    _label(fig, x_end, rf + slope * x_end, "CML beyond tangency: needs borrowing", xshift=-4,
                           xanchor="right", yanchor="bottom", yshift=8, size=small, color=quiet)
    # A soft halo under the frontier carries the eye; the line itself stays 2.5px.
    fig.add_scatter(x=vol, y=ret, mode="lines", line=dict(color="rgba(23, 74, 51, 0.12)", width=10),
                    hoverinfo="skip")
    fig.add_scatter(x=vol, y=ret, mode="lines", line=dict(color=COLOR["forest"], width=2.5),
                    hovertemplate="Efficient frontier (risky assets)<br>Volatility %{x:.1%}<br>Expected return %{y:.1%}"
                                  "<extra></extra>")
    if not compact:
        _label(fig, vol[-1], ret[-1], "Efficient frontier<br>(risky assets)", xshift=10, xanchor="left", yanchor="top",
               yshift=-8, color=COLOR["forest"])

    points = [("Min variance", f.min_variance), ("Tangency", f.tangency), ("Current", f.current),
              ("Optimized", f.optimal)]
    if compact:
        points = points[2:]
    for name, point in points:
        if point is None:
            continue
        sharpe = f"<br>Sharpe ratio {fmt.ratio(point.sharpe)}" if point.sharpe is not None else ""
        fig.add_scatter(x=[point.volatility], y=[point.expected_return], mode="markers", name=name,
                        marker=_POINTS[name], cliponaxis=False,
                        hovertemplate=f"<b>{name}</b><br>Volatility %{{x:.1%}}<br>Expected return %{{y:.1%}}{sharpe}"
                                      "<extra></extra>")
    cur, opt = f.current, f.optimal
    split = None if compact else _split_words(f)
    opt_text = "Optimized" + (f"<br>{split}" if split else "")
    if cur and opt and not compact:
        gap = np.hypot((opt.volatility - cur.volatility) / x_max, (opt.expected_return - cur.expected_return) / (y_hi - y_lo + pad))
        if gap <= 0.03:  # too close to label apart: one label for both
            _label(fig, opt.volatility, opt.expected_return, "Current ≈ " + opt_text[0].lower() + opt_text[1:],
                   xshift=-12, xanchor="right", yanchor="bottom", yshift=6)
        else:
            # The lines rise to the right, so above-left and below-right of a point are clear of them.
            upper, lower = (opt, cur) if opt.expected_return >= cur.expected_return else (cur, opt)
            for point in (upper, lower):
                up = point is upper
                _label(fig, point.volatility, point.expected_return, opt_text if point is opt else "Current",
                       xshift=-10 if up else 10, xanchor="right" if up else "left", yanchor="bottom" if up else "top",
                       yshift=6 if up else -6)
            if gap > 0.06:
                fig.add_annotation(x=opt.volatility, y=opt.expected_return, ax=cur.volatility, ay=cur.expected_return,
                                   xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2, arrowsize=1,
                                   arrowwidth=1.5, arrowcolor=COLOR["ink-2"], standoff=9, startstandoff=9, text="")
    if not compact:
        for name, point in (("Tangency", f.tangency), ("Min variance", f.min_variance)):
            if point is not None and not (opt and abs(point.volatility - opt.volatility) < x_max * 0.02):
                _label(fig, point.volatility, point.expected_return, name, xshift=10, yanchor="top", yshift=-6,
                       size=small, color=COLOR["ink-2"])
    fig.update_xaxes(tickformat=".0%", title_text="Volatility (a year)", title_standoff=14, nticks=7,
                     range=[0, x_max], showgrid=True, gridcolor=COLOR["rule"])
    fig.update_yaxes(tickformat=".0%", title_text="Expected return (a year)", title_standoff=14, nticks=6,
                     range=[min(0, y_lo - pad) if y_lo - pad < 0.005 else y_lo - pad, top])
    return fig


def risk_histogram(r: RiskMeasures) -> go.Figure:
    """The current portfolio's simulated returns over the horizon: the tail beyond the VaR in the
    loss colour, with the VaR and expected shortfall marked and labelled."""
    x = r.returns.values
    var, es = r.current.var, r.current.es
    lo, hi = np.quantile(x, [0.001, 0.999])
    edges = np.linspace(lo, hi, 61)
    counts, edges = np.histogram(np.clip(x, lo, hi), bins=edges)
    mids, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    share = counts / counts.sum()
    tail = mids <= -var
    fig = go.Figure(layout=_layout(hovermode="closest", bargap=0.08, showlegend=True, legend=_legend(),
                                   margin=dict(l=0, r=12, t=36, b=0)))
    for mask, name, colour in ((~tail, "Simulated returns", SERIES[2]), (tail, f"Worst {1 - r.confidence:.0%}", LOSS)):
        fig.add_bar(x=mids[mask], y=share[mask], width=width[mask] * 0.92, name=name,
                    marker=dict(color=colour, line=dict(width=0), cornerradius=2),
                    customdata=np.stack([edges[:-1][mask], edges[1:][mask]], axis=1),
                    hovertemplate="%{customdata[0]:.1%} to %{customdata[1]:.1%}<br>%{y:.1%} of periods<extra></extra>")
    # VaR labelled to the right of its line, expected shortfall (further out) to the left of its own,
    # on different rows, so the two never collide however close they are.
    for value, name, line, side, row in (
            (-var, f"VaR {fmt.pct(var)}", REFERENCE_LINE, "left", 0.98),
            (-es, f"Expected shortfall {fmt.pct(es)}", dict(color=COLOR["ink"], width=1.5), "right", 0.80)):
        fig.add_vline(x=value, line=line)
        fig.add_annotation(x=value, y=row, yref="paper", text=name, showarrow=False, xanchor=side,
                           xshift=5 if side == "left" else -5, yanchor="top", font=dict(size=11.5, color=COLOR["ink"]),
                           bgcolor=COLOR["surface"])
    fig.update_xaxes(tickformat=".0%", title_text=f"{r.horizon_label} return", title_standoff=12, nticks=7)
    fig.update_yaxes(tickformat=".0%", title_text="Share of periods", title_standoff=12, nticks=4)
    return fig


def _dates(p: GrowthProjection, today: date) -> list:
    """Projection years (calendar years) as dates, starting from today."""
    first = p.years[0]
    return [pd.Timestamp(today) + pd.DateOffset(years=y - first) for y in p.years]


def scenario_path(o: ScenarioOutcome, history_years: float = 2.0) -> go.Figure:
    """The portfolio through a shock: realized value so far (solid), then the projected median and
    range without the shock (dashed forest) and with it (dashed, loss colour), dropping at today."""
    fig = go.Figure(layout=_layout(hovermode="x unified", showlegend=True, legend=_legend(),
                                   margin=dict(l=0, r=12, t=36, b=0)))
    today = o.history.index[-1].date() if o.history is not None and len(o.history) else date.today()
    shocked_colour = LOSS if o.impact < 0 else GAIN
    band = {"shocked": "rgba(210, 122, 82, 0.13)" if o.impact < 0 else "rgba(11, 110, 68, 0.10)"}
    for key, p, line, name in (("base", o.base, dict(EXPECTED_LINE, color=COLOR["ink-3"]), "Without the shock"),
                               ("shocked", o.shocked, dict(color=shocked_colour, width=2, dash="4px,4px"), "With the shock")):
        if p is None:
            continue
        x = _dates(p, today)
        if key == "shocked":  # one band, around the scenario; two overlapping bands only muddy each other
            fig.add_scatter(x=x, y=p.upper, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
            fig.add_scatter(x=x, y=p.lower, mode="lines", line=dict(width=0), fill="tonexty", fillcolor=band[key],
                            hoverinfo="skip", showlegend=False)
        fig.add_scatter(x=x, y=p.median, mode="lines", line=line, name=name,
                        hovertemplate=f"%{{y:$,.0f}}<extra>{name} (median)</extra>")
    if o.history is not None and len(o.history):
        h = o.history.loc[o.history.index[-1] - pd.DateOffset(years=history_years):]
        fig.add_scatter(x=h.index, y=h, mode="lines", line=REALIZED_LINE, name="Actual",
                        hovertemplate="%{y:$,.0f}<extra>Actual</extra>")
        after = o.value_before * (1 + o.impact)
        fig.add_scatter(x=[h.index[-1], h.index[-1]], y=[o.value_before, after], mode="lines+markers",
                        line=dict(color=shocked_colour, width=2), marker=dict(size=[0, 9], color=shocked_colour,
                        line=dict(width=2, color=COLOR["surface"])), hoverinfo="skip", showlegend=False)
        _label(fig, h.index[-1], after, f"{fmt.pct(o.impact, signed=True)} today", xshift=-10, xanchor="right",
               yshift=-10 if o.impact < 0 else 10)
    fig.update_yaxes(tickprefix="$", tickformat="~s", nticks=5)
    fig.update_xaxes(tickformat="%Y", hoverformat="%b %Y")
    return fig


def contributions(labels: list[str], values: list[float], *, value_format=None) -> go.Figure:
    """Horizontal bars of each item's contribution to the portfolio's return: gains and losses in
    their colours, values written beside the bars in ink. Largest effects first."""
    fmt_value = value_format or (lambda v: fmt.pct(v, 1, signed=True))
    order = sorted(range(len(values)), key=lambda i: abs(values[i]))  # Plotly draws bottom-up
    ls, vs = [labels[i] for i in order], [values[i] for i in order]
    span = max((abs(v) for v in vs), default=0.01) or 0.01
    fig = go.Figure(layout=_layout(hovermode="closest", bargap=0.35, margin=dict(l=0, r=8, t=4, b=0)))
    fig.add_bar(y=ls, x=vs, orientation="h", marker=dict(color=[GAIN if v >= 0 else LOSS for v in vs],
                cornerradius=3, line=dict(width=0)), text=[fmt_value(v) for v in vs], textposition="outside",
                textfont=dict(size=12, color=COLOR["ink"]), cliponaxis=False,
                hovertemplate="%{y}: %{text}<extra></extra>")
    fig.add_vline(x=0, line=dict(color=COLOR["rule-strong"], width=1))
    lo = min(0, min(vs, default=0)) - span * 0.35
    hi = max(0, max(vs, default=0)) + span * 0.35
    fig.update_xaxes(range=[lo, hi], showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False, tickfont=dict(size=12, color=COLOR["ink-2"]))
    return fig


def projection(p: GrowthProjection, history=None) -> go.Figure:
    """Projected value: a dashed median inside a soft band, after the solid realized history."""
    fig = go.Figure(layout=_layout())
    fig.add_scatter(x=p.years, y=p.upper, mode="lines", line=dict(width=0), hoverinfo="skip")
    fig.add_scatter(x=p.years, y=p.lower, mode="lines", line=dict(width=0), fill="tonexty",
                    fillcolor=EXPECTED_BAND, hoverinfo="skip")
    if history is not None:
        fig.add_scatter(x=history.index, y=history, mode="lines", line=REALIZED_LINE,
                        hovertemplate="%{y:$,.0f}<extra>Actual</extra>")
    fig.add_scatter(x=p.years, y=p.median, mode="lines", line=EXPECTED_LINE,
                    hovertemplate="%{y:$,.0f}<extra>Projected median</extra>")
    fig.add_scatter(x=[p.years[-1]], y=[p.median[-1]], mode="markers", hoverinfo="skip",
                    marker=dict(size=9, color=COLOR["forest"], line=dict(width=2.5, color=COLOR["canvas"])))
    fig.update_yaxes(tickprefix="$", tickformat="~s", nticks=5)
    fig.update_xaxes(dtick=1 if len(p.years) <= 12 else 5)
    return fig


def allocation_slices(exposure: Exposure) -> list[tuple[str, str, float]]:
    """Returns (colour, label, weight) per slice, largest first, in the series colours.
    Drawn by ui.components.allocation (a CSS ring, crisp at any size) or legend."""
    slices = sorted(exposure.slices, key=lambda s: -s.weight)
    return [(SERIES[i % len(SERIES)], fmt.label(s.label), s.weight) for i, s in enumerate(slices)]
