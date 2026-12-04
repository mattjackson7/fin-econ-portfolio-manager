"""The application frame: the page list, the sidebar and the navigation between pages."""
from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class Destination:
    slug: str  # also the URL path and the icon name
    title: str
    file: str  # relative to app/


DESTINATIONS = (
    Destination("home", "Home", "views/home.py"),
    Destination("assistant", "Assistant", "views/assistant.py"),
    Destination("portfolio", "Portfolio", "views/portfolio.py"),
    Destination("optimize", "Optimize", "views/optimize.py"),
    Destination("scenarios", "Scenarios", "views/scenarios.py"),
    Destination("research", "Research", "views/research.py"),
    Destination("trade", "Trade", "views/trade.py"),
    Destination("goals", "Goals", "views/goals.py"),
    Destination("settings", "Settings", "views/settings.py"),
)

_BY_SLUG = {d.slug: d for d in DESTINATIONS}


def page(slug: str) -> str:
    """Takes a page slug ("research"); returns what st.page_link needs to link to it."""
    return _BY_SLUG[slug].file


def navigate():
    """Registers the pages, draws the sidebar and returns the page to run."""
    pages = [st.Page(d.file, title=d.title, url_path=None if d.slug == "home" else d.slug,
                     default=d.slug == "home") for d in DESTINATIONS]
    current = st.navigation(pages, position="hidden")
    _sidebar(next(d.slug for d in DESTINATIONS if d.title == current.title))
    return current


def _sidebar(active: str) -> None:
    with st.sidebar:
        st.html('<div class="brand"><span class="brand-mark"></span><div class="brand-name">STRATOS</div>'
                '<div class="brand-sub">AI Portfolio Manager</div></div>')
        for d in DESTINATIONS:
            with st.container(key=f"nav-{d.slug}"):
                st.page_link(d.file, label=d.title, width="stretch")
    st.html(f"<style>.st-key-nav-{active} a[data-testid='stPageLink-NavLink']{{"
            "color:var(--night-ink);background:rgba(232,237,233,.09);"
            "box-shadow:inset 0 0 0 1px rgba(232,237,233,.07)}}</style>")
