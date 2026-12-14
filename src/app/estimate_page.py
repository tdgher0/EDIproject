"""Keep the estimator inputs and its results together in the workspace."""
import streamlit as st

from .estimate_runner import submit_estimate
from .estimate_settings import estimate_settings
from .results.summary import render_results
from .room_photo import preview_room_photo


def render_estimator():
    st.title("New estimate", anchor=False)
    st.write("Upload a room photo, set your rates, and review the measurement and cost.")

    with st.container(key="workspace_columns"):
        inputs, output = st.columns([0.87, 1.13], gap="large")
        with inputs, st.container(border=True, key="workspace_input"):
            st.subheader("Room photo", anchor=False)
            upload = st.file_uploader(
                "Room photo", type=["jpg", "jpeg", "png"], label_visibility="collapsed",
                key="room_photo", on_change=lambda: st.session_state.pop("estimate", None),
            )
            ready = upload is not None and preview_room_photo(upload.getvalue())
            with st.form("estimate_settings", border=False):
                options, included = estimate_settings()
                submitted = st.form_submit_button(
                    "Calculate estimate", type="primary", disabled=not ready, width="stretch",
                )
            if submitted and ready:
                submit_estimate(upload, options, included)

        with output, st.container(border=True, key="workspace_output"):
            if "estimate" in st.session_state:
                render_results(*st.session_state.estimate)
            else:
                st.header("Estimate", anchor=False)
                st.caption("Upload a clear photo and calculate an estimate to see your results here.")
