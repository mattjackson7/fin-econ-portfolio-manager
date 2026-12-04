"""Plotly figures for the dashboard, built only from the contracts in services/contracts.py.

One visual rule runs through all of them: realized history is a solid forest line; a
projection forward in time is a dashed line inside a soft band; and charts whose axes are
themselves estimates (the frontier) say "Expected" in their heading. An estimate is never drawn
the way history is. Draw them with ui.components.chart(fig).
"""
from __future__ import annotations

import plotly.graph_objects as go

from services.contracts import EfficientFrontier, Exposure, GrowthProjection, PerformanceHistory
from ui import format as fmt
from ui.tokens import BENCHMARK_LINE, COLOR, EXPECTED_BAND, EXPECTED_LINE, FONT, REALIZED_LINE, SERIES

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


def frontier(f: EfficientFrontier) -> go.Figure:
    """Expected return against volatility: the frontier, and the current and optimal portfolios."""
    fig = go.Figure(layout=_layout(hovermode="closest"))
    if f.risk_free_rate is not None and f.optimal is not None and f.optimal.volatility > 0:
        slope = (f.optimal.expected_return - f.risk_free_rate) / f.optimal.volatility
        x_end = max(f.volatility)
        fig.add_scatter(x=[0, x_end], y=[f.risk_free_rate, f.risk_free_rate + slope * x_end],
                        mode="lines", line=dict(color=COLOR["ink-4"], width=1, dash="2px,4px"),
                        hoverinfo="skip")
    fig.add_scatter(x=f.volatility, y=f.expected_return, mode="lines", line=dict(color=SERIES[1], width=2),
                    hovertemplate="Volatility %{x:.1%}<br>Expected return %{y:.1%}<extra></extra>")
    points = ((f.optimal, "Optimized", COLOR["surface"], "middle left"),
              (f.current, "Current", COLOR["forest"], "middle right"))
    for point, name, fill, place in points:
        if point is None:
            continue
        fig.add_scatter(x=[point.volatility], y=[point.expected_return], mode="markers+text", text=[f" {name} "],
                        textposition=place, textfont=dict(size=12.5, color=COLOR["ink"]),
                        marker=dict(size=11, color=fill, line=dict(width=2, color=COLOR["forest"])),
                        hovertemplate=f"{name}<br>Volatility %{{x:.1%}}<br>Expected return %{{y:.1%}}<extra></extra>")
    fig.update_xaxes(tickformat=".0%", title_text="Volatility", title_standoff=14, nticks=5)
    fig.update_yaxes(tickformat=".0%", title_text="Expected return", title_standoff=14, nticks=5)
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
