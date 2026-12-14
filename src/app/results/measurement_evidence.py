"""Make the wall mask and depth predictions inspectable after estimation."""
from io import BytesIO

import streamlit as st
from PIL import Image

from .evidence_preview import depth_preview, mask_preview

_MASKS = {
    "Paintable surface": [("paintable_mask", (147, 166, 100))],
    "Detected wall": [("wall_mask", (147, 166, 100))],
    "Doors and windows": [("door_mask", (236, 96, 58)), ("window_mask", (63, 130, 238))],
}
_DEPTHS = {"Relative depth": "relative_depth", "Metric depth": "metric_depth"}


def render_evidence(result, photo, options):
    choice = st.selectbox("View", [*_MASKS, *_DEPTHS])
    if choice in _MASKS:
        preview = Image.fromarray(mask_preview(photo, result, _MASKS[choice]))
        if choice == "Paintable surface":
            st.caption("The olive overlay shows the surface included in the estimate.")
        elif choice == "Doors and windows":
            st.caption("Doors appear in orange and windows in blue.")
    else:
        preview = Image.fromarray(depth_preview(result[_DEPTHS[choice]]))
        st.caption("Image contrast is normalized to make depth differences visible.")
    st.image(preview, caption=choice, width="stretch")
    data = BytesIO()
    preview.save(data, format="PNG")
    st.download_button(
        "Download evidence", data.getvalue(), f"{choice.lower().replace(' ', '-')}.png",
        "image/png", on_click="ignore", icon=":material/download:",
    )
    st.caption(
        f'Calibration factor {options["calibration_factor"]:g} · '
        f'Maximum depth jump {options["max_depth_jump"]:g} m'
    )
