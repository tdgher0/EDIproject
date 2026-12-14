"""Present camera and depth settings for calibrated measurements."""
import streamlit as st


def measurement_inputs():
    """Return the same calibration defaults used by the previous estimator."""
    fields = (
        ("calibration_factor", "Calibration factor", 1059.0, 0.000001),
        ("camera_fx", "Camera focal length fx", 529.5, 0.000001),
        ("camera_fy", "Camera focal length fy", 529.5, 0.000001),
        ("camera_cx", "Camera centre cx", 365.0, 0.0),
        ("camera_cy", "Camera centre cy", 265.0, 0.0),
        ("max_depth_jump", "Maximum depth jump (m)", 0.025, 0.0),
    )
    values = {}
    with st.expander("Camera and calibration"):
        st.caption("The area depends on how well these settings match your camera and photo.")
        columns = st.columns(2)
        for index, (key, label, default, minimum) in enumerate(fields):
            with columns[index % 2]:
                values[key] = st.number_input(
                    label, min_value=minimum, value=default, format="%.6f",
                )
    return values
