"""Provide the common brand link and the navigation for each page."""
import streamlit as st


def render_site_header(home, workspace, *, on_home):
    with st.container(horizontal=True, vertical_alignment="center", key="site_header"):
        with st.container(width="content", key="site_brand"):
            st.page_link(home, label="Wall Paint Estimator")
        with st.container(
            horizontal=True, horizontal_alignment="right", vertical_alignment="center",
            width="stretch", gap="small", key="site_links",
        ):
            if on_home:
                st.markdown("[How it works](#how-it-works)")
                st.markdown("[About the project](#about-the-project)")
                if st.button("Open workspace", type="primary", key="nav_workspace"):
                    st.switch_page(workspace)
            else:
                st.page_link(home, label="Back to home", icon=":material/arrow_back:")
