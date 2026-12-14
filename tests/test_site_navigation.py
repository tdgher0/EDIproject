"""Verify the homepage and estimator are separate, registered pages."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ENTRY = Path(__file__).resolve().parents[1] / "src/app/app_final.py"


def test_homepage_leads_to_workspace():
    app = AppTest.from_file(ENTRY).run()
    assert not app.exception
    assert app.title[0].value == "Estimate paint from a room photo."
    assert [heading.value for heading in app.header] == ["How it works", "About the project"]
    assert not app.file_uploader

    app.button(key="nav_workspace").click().run()
    assert not app.exception
    assert app.title[0].value == "New estimate"
    assert app.file_uploader[0].label == "Room photo"
    assert app.button[0].disabled
