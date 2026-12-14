"""Check calibration and camera values before loading models."""
import numpy as np


def validate_measurement(calibration_factor, camera, max_depth_jump):
    values = dict(zip(("camera_fx", "camera_fy", "camera_cx", "camera_cy"), camera))
    values["calibration_factor"] = calibration_factor
    if max_depth_jump is not None:
        values["max_depth_jump"] = max_depth_jump

    for name, value in values.items():
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"{name} must be a numeric scalar")
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")

    for name in ("calibration_factor", "camera_fx", "camera_fy"):
        if values[name] <= 0:
            raise ValueError(f"{name} must be positive")
    if max_depth_jump is not None and max_depth_jump < 0:
        raise ValueError("max_depth_jump must be non-negative")
