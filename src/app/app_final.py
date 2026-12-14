"""Launch the public homepage and the separate estimator workspace."""
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.site_header import render_site_header

st.set_page_config(
    page_title="Wall Paint Estimator", page_icon=":material/format_paint:",
    layout="wide", initial_sidebar_state="collapsed",
)
workspace = st.Page("app_pages/workspace.py", title="Workspace", url_path="workspace")
home = st.Page("app_pages/home.py", title="Wall Paint Estimator", default=True)
page = st.navigation([home, workspace], position="hidden")

st.html(Path(__file__).with_name("site.css"))
render_site_header(home, workspace, on_home=page is home)
page.run()
