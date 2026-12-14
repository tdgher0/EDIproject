"""Reference-object and MiDaS scale calculations."""
import numpy as np


def _validate_positive_finite(value, name: str):
    """Require positive finite values."""
    if isinstance(value, (float, int)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    else:
        if not np.isfinite(value).all() or (value <= 0).any():
            raise ValueError(f"{name} must be positive and finite")


def reference_depth_from_height(reference_real_height_m: float,
                                reference_pixel_height: float,
                                fy: float) -> np.float32:
    """Apply pinhole projection using physical height and pixel height."""
    _validate_positive_finite(reference_real_height_m, "reference_real_height_m")
    _validate_positive_finite(reference_pixel_height, "reference_pixel_height")
    _validate_positive_finite(fy, "fy")
    depth = reference_real_height_m * fy / reference_pixel_height
    return np.float32(depth)


def fit_midas_single_scale(midas_value: np.ndarray,
                           metric_depth_m: np.ndarray) -> float:
    """Average the metric-depth and inverse-depth product over valid pairs."""
    if midas_value.shape != metric_depth_m.shape:
        raise ValueError("midas_value and metric_depth_m must have the same shape")
    midas_valid = np.isfinite(midas_value) & (midas_value > 0)
    depth_valid = np.isfinite(metric_depth_m)
    mask = midas_valid & depth_valid
    if not mask.any():
        raise ValueError("No valid pixels to fit the MiDaS scale")
    a = np.mean(metric_depth_m[mask] * midas_value[mask])
    return float(a)


def metric_depth_from_midas(relative_depth: np.ndarray,
                            scale_a: float) -> np.ndarray:
    """Convert inverse depth to metres and mark invalid pixels as NaN."""
    out = np.full_like(relative_depth, np.nan, dtype=np.float32)
    valid = np.isfinite(relative_depth) & (relative_depth > 0)
    if valid.any():
        out[valid] = scale_a / relative_depth[valid]
    return out
