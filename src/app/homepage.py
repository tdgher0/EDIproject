"""Explain the estimator and link visitors to the workspace."""
from pathlib import Path

import streamlit as st

from .project_overview import render_project_overview

ASSETS = Path(__file__).with_name("assets")


def render_homepage():
    with st.container(key="home_hero"):
        copy, photo = st.columns([0.94, 1.06], gap="large", vertical_alignment="center")
        with copy:
            st.title("Estimate paint from a room photo.", anchor=False)
            st.write(
                "Measure the paintable wall, see what was excluded, "
                "and estimate materials and labour."
            )
            if st.button("Open workspace", type="primary", icon=":material/arrow_forward:"):
                st.switch_page("app_pages/workspace.py")
        with photo:
            st.image(str(ASSETS / "cream-room.jpg"), width="stretch")

    with st.container(key="home_process"):
        st.header("How it works")
        for column, (icon, title, detail) in zip(st.columns(3), (
            ("photo_camera", "Upload a room photo", "Use a clear photo with the wall in view."),
            ("crop_free", "See the measured wall", "Inspect the detected wall, doors and windows."),
            ("receipt_long", "Review the estimate", "Check materials and labour using your rates."),
        )):
            with column:
                st.subheader(title, anchor=False, icon=f":material/{icon}:")
                st.write(detail)

    render_project_overview(ASSETS)
