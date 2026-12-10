"""Reusable pieces of the interface. Pages are built only from these and Streamlit widgets.

Every function draws one thing and takes plain values (text already formatted by
ui.format). Anything that is data and might be missing has an empty state here, so pages
never improvise one.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from html import escape

import streamlit as st

from ui import format as fmt
from ui.format import DASH

# ---- Text ----


def page_header(title: str, intro: str | None = None) -> None:
    """The title block that opens every page except Home."""
    intro_html = f'<p class="page-intro">{escape(intro)}</p>' if intro else ""
    st.html(f'<header class="page-header"><h1 class="page-title">{escape(title)}</h1>{intro_html}</header>')


def label(text: str, note: str | None = None) -> None:
    """A small tracked capital label that names a block, with an optional quiet note."""
    note_html = f'<span class="label-note">{escape(note)}</span>' if note else ""
    st.html(f'<div class="label-row"><span class="label">{escape(text)}</span>{note_html}</div>')


def note(text: str) -> None:
    """A line of secondary text."""
    st.html(f'<p class="note">{escape(text)}</p>')


def hero(caption: str, value: str | None, change: str | None = None,
         period: str | None = None, empty: str | None = None, placeholder: str = DASH) -> None:
    """The large figure at the top of a page: caption, value, and its change over a period.
    With no value, the figure rests as a muted placeholder and the empty text says what will fill it."""
    if value is None:
        detail = f'<p class="hero-empty">{escape(empty)}</p>' if empty else ""
        figure = f'<div class="hero-value is-empty" aria-label="No value yet">{escape(placeholder)}</div>'
    else:
        tone = "negative" if change and change.startswith("−") else "positive"
        period_html = f'<span class="hero-period">{escape(period)}</span>' if period else ""
        detail = (f'<p class="hero-change {tone}">{escape(change)}{period_html}</p>' if change else "")
        figure = f'<div class="hero-value">{escape(value)}</div>'
    st.html(f'<section class="hero"><div class="label">{escape(caption)}</div>{figure}{detail}</section>')


# ---- Figures ----


@dataclass(frozen=True)
class Stat:
    """One figure in a stat row. basis "expected" marks a model estimate."""

    label: str
    value: str | None = None
    note: str | None = None
    basis: str | None = None  # "realized" or "expected"


def stats(items: list[Stat]) -> None:
    """A row of figures divided by hairlines. Missing values show as a dash."""
    cells = []
    for s in items:
        value = escape(s.value) if s.value is not None else DASH
        empty = " is-empty" if s.value is None else ""
        tag = (f'<span class="basis basis-{s.basis}">{"Expected" if s.basis == "expected" else "Realized"}</span>'
               if s.basis else "")
        foot = f'<div class="stat-note">{escape(s.note)}</div>' if s.note else ""
        cells.append(f'<div class="stat"><div class="stat-label">{escape(s.label)}{tag}</div>'
                     f'<div class="stat-value{empty}">{value}</div>{foot}</div>')
    st.html(f'<div class="stats" style="--n:{len(items)}">{"".join(cells)}</div>')


def chart(fig=None, *, height: int = 320, width: int | None = None, empty: str = "",
          x_title: str | None = None, y_title: str | None = None, key: str | None = None) -> None:
    """Draws a Plotly figure from ui.charts, or, with no figure, an empty frame of the same
    size: faint gridlines, optional axis titles, and a line saying what will appear.
    width fixes the size (for round charts); otherwise the chart fills its column."""
    if fig is not None:
        fig.update_layout(height=height, width=width)
        st.plotly_chart(fig, theme=None, key=key, width="content" if width else "stretch",
                        config={"displayModeBar": False, "responsive": width is None})
        return
    rules = "".join(f'<span style="top:{i * 25}%"></span>' for i in range(5))
    axes = ""
    if x_title:
        axes += f'<span class="axis-x">{escape(x_title)}</span>'
    if y_title:
        axes += f'<span class="axis-y">{escape(y_title)}</span>'
    framed = " has-axes" if axes else ""
    st.html(f'<div class="chart-empty{framed}" style="height:{height}px">'
            f'<div class="chart-rules">{rules}</div>{axes}'
            f'<p class="chart-empty-text">{escape(empty)}</p></div>')


def allocation(slices: list[tuple[str, str, float]] | None, empty: str) -> None:
    """A ring of weights beside its legend. slices are (colour, label, weight) from
    charts.allocation_slices; with none, the ring rests empty beside the empty text."""
    if not slices:
        st.html(f'<div class="alloc"><span class="ring is-empty" aria-hidden="true"></span>'
                f'<p class="alloc-empty">{escape(empty)}</p></div>')
        return
    stops, start = [], 0.0
    for colour, _, weight in slices:
        end = start + weight * 360
        stops.append(f"{colour} {start:.2f}deg {max(start, end - 1.2):.2f}deg, var(--bg) {max(start, end - 1.2):.2f}deg {end:.2f}deg")
        start = end
    items = "".join(f'<li><span class="swatch" style="background:{c}"></span>'
                    f'<span class="legend-label">{escape(text)}</span><span class="legend-value">{fmt.pct(w, 0)}</span></li>'
                    for c, text, w in slices)
    st.html(f'<div class="alloc"><span class="ring" role="img" aria-label="Allocation" '
            f'style="background:conic-gradient({", ".join(stops)})"></span><ul class="legend">{items}</ul></div>')


def steps(items: list[tuple[str, str, str, str | None]]) -> None:
    """A numbered chain of decisions: (title, result, why, formula or None) for each step, in order.
    The result is set large beside the title; the formula sits underneath in small type."""
    rows = []
    for i, (title, value, detail, formula) in enumerate(items, 1):
        formula_html = f'<p class="trail-formula">{escape(formula)}</p>' if formula else ""
        rows.append(f'<li class="trail-step"><span class="trail-n">{i}</span><div class="trail-body">'
                    f'<div class="trail-head"><span class="trail-title">{escape(title)}</span>'
                    f'<span class="trail-value">{escape(value)}</span></div>'
                    f'<p class="trail-detail">{escape(detail)}</p>{formula_html}</div></li>')
    st.html(f'<ol class="trail">{"".join(rows)}</ol>')


def changes(mix: list[tuple[str, str, str]], items: list[tuple[str, str, str, str]]) -> None:
    """What changed since the last portfolio: the asset-class mix as (name, before, after), then each
    decision that moved as (step, before, after, why)."""
    mix_html = "".join(f'<div class="change-mix-row"><span>{escape(n)}</span><span class="change-from">{escape(b)}'
                       f'</span><span class="change-arrow">→</span><span class="change-to">{escape(a)}</span></div>'
                       for n, b, a in mix)
    rows = "".join(f'<li><span class="change-step">{escape(t)}</span><span class="change-values">{escape(b)} → '
                   f'{escape(a)}</span>{f"<p>{escape(why)}</p>" if why else ""}</li>' for t, b, a, why in items)
    st.html(f'<div class="change-card"><div class="label">What changed since the last portfolio</div>'
            f'<div class="change-mix">{mix_html}</div><ul class="change-list">{rows}</ul></div>')


def table(columns: list[str], rows: list[list[str]], *, empty: str, numeric: set[int] = frozenset()) -> None:
    """A quiet table. columns are headings; rows are already-formatted cells. numeric holds
    the indexes of right-aligned figure columns. With no rows, empty explains why."""
    def cls(i):
        return ' class="num"' if i in numeric else ""

    head = "".join(f"<th{cls(i)}>{escape(c)}</th>" for i, c in enumerate(columns))
    thead = f"<thead><tr>{head}</tr></thead>" if any(columns) else ""
    kind = "data" if any(columns) else "data pairs"
    if rows:
        body = "".join("<tr>" + "".join(f"<td{cls(i)}>{escape(v)}</td>" for i, v in enumerate(r)) + "</tr>"
                       for r in rows)
    else:
        body = f'<tr class="table-empty"><td colspan="{len(columns)}">{escape(empty)}</td></tr>'
    st.html(f'<div class="table-wrap"><table class="{kind}">{thead}<tbody>{body}</tbody></table></div>')


def empty(title: str, body: str | None = None) -> None:
    """An empty state for a block that has nothing to show yet."""
    body_html = f"<p>{escape(body)}</p>" if body else ""
    st.html(f'<div class="empty"><p class="empty-title">{escape(title)}</p>{body_html}</div>')


def statement(headline: str, detail: str | None = None) -> None:
    """A sentence set large in italic serif, with an optional line of detail beneath."""
    detail_html = f'<p class="statement-detail">{escape(detail)}</p>' if detail else ""
    st.html(f'<div class="statement"><p class="statement-headline">{escape(headline)}</p>{detail_html}</div>')


def gap(px: int) -> None:
    """Vertical space between sections, beyond the standard gap."""
    st.html(f'<div style="height:{int(px)}px" aria-hidden="true"></div>')


def meter(value: float | None, out_of: int = 10) -> None:
    """A segmented meter, e.g. risk tolerance on 1-10. None draws it unfilled."""
    filled = 0 if value is None else round(value)
    cells = "".join(f'<span class="{"on" if i < filled else ""}"></span>' for i in range(out_of))
    st.html(f'<div class="meter" aria-hidden="true">{cells}</div>')


# ---- Containers and actions ----


def split(key: str, weights=(1.6, 1)):
    """The two-column page layout: a main column and a side column of cards. Below about
    1200px wide the side column moves under the main one. Returns the two columns."""
    with st.container(key=f"split-{key}"):
        return st.columns(list(weights), gap="large")


def with_action(key: str):
    """A row of content with an action at its end. The action column takes the width of what
    it holds, so a button is never squeezed; the content takes the rest. Returns the columns."""
    with st.container(key=f"action-row-{key}"):
        return st.columns([3, 1], gap="large", vertical_alignment="bottom")


@contextmanager
def card(key: str):
    """A softly bordered panel. Use as `with card("allocation"):`."""
    with st.container(key=f"card-{key}"):
        yield


def card_title(text: str, note: str | None = None) -> None:
    """The heading inside a card."""
    label(text, note)


def link(text: str, page, *, key: str, primary: bool = True) -> None:
    """A button that navigates to another page. page is a st.Page from the navigation."""
    style = "cta" if primary else "cta-quiet"
    with st.container(key=f"{style}-{key}"):
        st.page_link(page, label=text)


def divider() -> None:
    """A hairline across the content."""
    st.html('<hr class="rule" />')


# ---- Scenarios ----


def scenario_view(o, *, compact: bool = False, key: str = "scenario") -> None:
    """A shock applied to a copy of the portfolio (a services.contracts.ScenarioOutcome): the
    immediate effect, the value through the shock, what drove it, and goal chances before and
    after. compact is the version drawn inside the assistant's chat."""
    from ui import charts  # charts imports plotly; keep this module light for pages that don't draw

    change = o.value_before * o.impact
    which = "optimized" if o.portfolio == "optimized" else "current"
    basis = "expected" if o.kind == "factor" else None  # a replay applies real past returns, not an estimate
    stats([Stat("Immediate effect", fmt.pct(o.impact, signed=True), note=f"on your {which} portfolio", basis=basis),
           Stat("Change in value", ("+" if change > 0 else "") + fmt.money(change)),
           Stat("Value after", fmt.money(o.value_before + change), note=f"from {fmt.money(o.value_before)}")])
    gap(16)
    label("Your portfolio through the shock", "Expected · the band holds the middle 80% of outcomes")
    chart(charts.scenario_path(o), height=240 if compact else 320, key=f"{key}-path")

    drivers = [(f.label + (" (typical co-move)" if f.implied else ""), f.contribution) for f in o.factors]
    by_fund = sorted(o.funds, key=lambda f: -abs(f.contribution))
    if compact:
        if drivers:
            table(["What moved", "Move", "Effect"],
                  [[f.label + (" *" if f.implied else ""), f.move, fmt.pct(f.contribution, 1, signed=True)]
                   for f in o.factors[:5]], numeric={1, 2}, empty="")
        else:
            table(["Fund", "Return", "Effect"],
                  [[f.ticker, fmt.pct(f.fund_return, 0, signed=True), fmt.pct(f.contribution, 1, signed=True)]
                   for f in by_fund[:5]], numeric={1, 2}, empty="")
        if o.explanation:
            note(o.explanation[-1])
        return

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        if drivers:
            label("What drives it", "Contribution to the portfolio's return")
            chart(charts.contributions([d[0] for d in drivers], [d[1] for d in drivers]),
                  height=max(150, 44 * len(drivers) + 30), key=f"{key}-factors")
        top = by_fund[:10]
        label("By fund", "Contribution to the portfolio's return")
        chart(charts.contributions([f.ticker for f in top], [f.contribution for f in top]),
              height=max(150, 32 * len(top) + 30), key=f"{key}-funds")
    with right:
        label("Goal chances", "Before and after the shock")
        table(["Goal", "Before", "After"],
              [[g.name, fmt.pct(g.before, 0), fmt.pct(g.after, 0)] for g in o.goals],
              numeric={1, 2}, empty="Add goals in Settings to see how the shock changes your chances.")
        label("Funds", "Weight · fund's move · effect")
        table(["Fund", "Weight", "Move", "Effect"],
              [[f.ticker, fmt.pct(f.weight, 0), fmt.pct(f.fund_return, 1, signed=True),
                fmt.pct(f.contribution, 1, signed=True)] for f in by_fund],
              numeric={1, 2, 3}, empty="")
    label("How this was worked out")
    st.html('<ul class="explain">' + "".join(f"<li>{escape(line)}</li>" for line in o.explanation) + "</ul>")


# ---- Funds ----


def fund_rows(columns: list[str], rows: list[tuple[str, list[str]]], *, key: str, detail, empty: str,
              numeric: set[int] = frozenset(), widths: list[float] | None = None) -> None:
    """A table of funds like table(), where each ticker opens a fund card (fund_card). columns are
    headings (the first is the fund); rows are (ticker, [the other cells, formatted]); numeric holds
    the indexes (into columns) of right-aligned cells; detail(ticker) returns a FundDetail or None."""
    widths = widths or [0.9] + [1.0] * (len(columns) - 1)

    def cell(text, i, head=False):
        cls = ("fr-head" if head else "fr-cell") + (" num" if i in numeric else "")
        st.html(f'<div class="{cls}">{escape(text)}</div>')

    with st.container(key=f"fundrows-{key}", gap=None):
        for col, (i, text) in zip(st.columns(widths, gap="small"), enumerate(columns)):
            with col:
                cell(text, i, head=True)
        if not rows:
            st.html(f'<div class="fr-empty">{escape(empty)}</div>')
            return
        for n, (ticker, cells) in enumerate(rows):
            cols = st.columns(widths, gap="small", vertical_alignment="center")
            with cols[0]:
                if st.button(ticker, key=f"fund-{key}-{n}-{ticker}", type="tertiary"):
                    fund_card(detail(ticker))
            for i, (col, text) in enumerate(zip(cols[1:], cells), start=1):
                with col:
                    cell(text, i)


@st.dialog("Fund facts", width="large")
def fund_card(d) -> None:
    """A fund's facts, its last year of returns and a link to its official page (a FundDetail)."""
    from services.contracts import PerformanceHistory
    from ui import charts

    if d is None:
        empty("No details for this fund.")
        return
    st.html(f'<p class="fund-ticker">{escape(d.ticker)}</p><h2 class="fund-name">{escape(d.name)}</h2>')
    stats([Stat("Expense ratio", f"{d.expense_ratio:.2f}%" if d.expense_ratio is not None else None),
           Stat("Fund size", fmt.compact_money(d.assets_millions * 1e6) if d.assets_millions else None),
           Stat("Your weight", fmt.pct(d.client_weight) if d.client_weight is not None else None)])
    gap(8)
    facts = [["Issuer", d.issuer or DASH], ["Asset class", fmt.label(d.asset_class)], ["Category", fmt.label(d.category)],
             ["ESG score", f"{d.esg_score:.0f} of 100" if d.esg_score is not None else "Not rated"],
             ["Morningstar rating", f"{d.morningstar:.0f} of 5 stars" if d.morningstar else "Not rated"],
             ["Launched", d.inception or DASH]]
    table(["", ""], facts, numeric={1}, empty="")
    if d.one_year is not None:
        gap(8)
        label("Last 12 months", "Realized price return")
        chart(charts.performance(PerformanceHistory(cumulative=d.one_year)), height=200, key=f"fund-year-{d.ticker}")
    if d.fact_url:
        st.link_button("Open fund facts ↗", d.fact_url, type="secondary")
        note(f"Opens the fund's official page at {d.issuer or 'the issuer'}, in a new tab.")
