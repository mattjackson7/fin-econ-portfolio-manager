"""Dashboard entry point. Run with: streamlit run app/Home.py

This file only sets up the frame: page settings, the design system and navigation. Each
page lives in app/views/; see app/README.md for how the dashboard is organised.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # lets the app import models/

import streamlit as st  # noqa: E402

from services import persist  # noqa: E402
from ui import shell, theme  # noqa: E402

st.set_page_config(page_title="Stratos", page_icon=":material/landscape:", layout="wide",
                   initial_sidebar_state="auto")
theme.apply()
current = shell.navigate()  # registers the pages first, so the address bar's page is kept
persist.sync()  # the client's setup and chat, kept in this browser (services/persist.py)
current.run()
