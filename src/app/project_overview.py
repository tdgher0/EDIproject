"""Show the project methodology and a sample measurement overlay."""
import streamlit as st


def render_project_overview(assets):
    with st.container(key="project_overview"):
        description, example = st.columns([0.8, 1.2], gap="large")
        with description:
            st.header("About the project")
            st.write(
                "The system identifies walls, doors and windows in a room photo. "
                "It combines the paintable region with calibrated depth to estimate "
                "the surface area, then applies your coverage and labour rates."
            )
            st.caption(
                "Accuracy depends on the photo and camera calibration. "
                "Check important measurements on site before buying materials."
            )
        with example:
            original, marked = st.columns(2, gap="small")
            original.image(str(assets / "cream-room.jpg"), caption="Example room", width="stretch")
            marked.image(str(assets / "cream-room-mask.jpg"), caption="Detected paintable wall", width="stretch")
