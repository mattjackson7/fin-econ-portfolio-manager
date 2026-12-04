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
