"""Applies the design system to every page: the token variables, then styles.css."""
from functools import lru_cache
from pathlib import Path

import streamlit as st

from ui.icons import mask
from ui.tokens import COLOR, EASE, FONT, RADIUS

_CSS = Path(__file__).with_name("styles.css")


@lru_cache(maxsize=1)
def _stylesheet(_mtime: float) -> str:  # keyed on the file time, so edits show on save
    tokens = {**{f"--{k}": v for k, v in COLOR.items()},
              **{f"--{k}": v for k, v in FONT.items()},
              **{f"--radius-{k}": v for k, v in RADIUS.items()},
              "--ease": EASE}
    root = ":root{" + ";".join(f"{k}:{v}" for k, v in tokens.items()) + "}"
    icons = "".join(f".st-key-nav-{name}{{--icon:{mask(name)}}}" for name in
                    ("home", "portfolio", "optimize", "research", "trade", "goals", "settings"))
    icons += f":root{{--icon-arrow:{mask('arrow')};--logo:{mask('logo')}}}"
    return root + icons + _CSS.read_text()


def apply() -> None:
    """Injects the stylesheet. Call once per run, before anything is drawn."""
    st.html(f"<style>{_stylesheet(_CSS.stat().st_mtime)}</style>")
