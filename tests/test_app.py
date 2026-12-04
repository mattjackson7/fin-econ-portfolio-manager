"""Dashboard smoke tests: every page renders without an error, and client answers entered in
Settings are stored through models/intake.py."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from models.intake import missing

ENTRY = str(Path(__file__).resolve().parents[1] / "app" / "Home.py")

PAGES = ["views/home.py", "views/portfolio.py", "views/optimize.py", "views/scenarios.py", "views/research.py",
         "views/trade.py", "views/goals.py", "views/settings.py"]


def _app() -> AppTest:
    at = AppTest.from_file(ENTRY, default_timeout=30)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _app()
    at.switch_page(page).run()
    assert not at.exception, at.exception


def test_settings_store_answers_in_intake():
    at = _app()
    at.switch_page("views/settings.py").run()
    at.number_input(key="set-age").set_value(32).run()
    intake = at.session_state["client_intake"]
    assert intake["age"] == 32
    assert "age" not in [f.name for f in missing(intake)]
