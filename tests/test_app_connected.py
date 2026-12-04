"""With the models connected, every page renders real figures for a complete client."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from models.intake import new_intake, set_values

ROOT = Path(__file__).resolve().parents[1]
ENTRY = str(ROOT / "app" / "Home.py")
PAGES = ["views/portfolio.py", "views/optimize.py", "views/scenarios.py", "views/research.py", "views/trade.py", "views/goals.py",
         "views/settings.py", "views/home.py"]

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "prices.csv").exists(), reason="no price data")


def complete_intake():
    intake = new_intake("individual")
    errors = set_values(intake, {
        "age": 32, "investable_assets": 120_000, "annual_savings": 20_000, "savings_until_age": 62,
        "goals": [{"name": "House", "amount": 90_000, "start_age": 36},
                  {"name": "Retirement income", "amount": 5_000, "start_age": 62, "end_age": 90, "per_year": 12}],
        "max_loss": 0.20, "certainty_equivalent": 0.03})
    assert errors == []
    return intake


def test_connected_pages_render_with_figures():
    at = AppTest.from_file(ENTRY, default_timeout=180)
    at.session_state["client_intake"] = complete_intake()
    at.run()
    assert not at.exception, at.exception
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, (page, at.exception)
    at.switch_page("views/portfolio.py").run()
    shown = " ".join([m.value for m in at.markdown] + [str(getattr(e, "value", "")) for e in at.main])
    assert "$120,000" in shown and "No holdings yet" not in shown
