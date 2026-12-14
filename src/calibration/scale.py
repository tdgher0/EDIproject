"""Single-anchor depth calibration."""
import numpy as np

from .reference_object import metric_depth_from_midas, reference_depth_from_height


def compute_calibration_factor(
    reference_height_m: float,
    reference_pixel_height: int,
    camera_fy: float,
    midas_rel_depth_at_ref: float,
) -> float:
    """Derive an inverse-depth scale from one measured reference."""
    if reference_height_m <= 0:
        raise ValueError("reference_height_m must be positive")
    if reference_pixel_height <= 0:
        raise ValueError("reference_pixel_height must be positive")
    if camera_fy <= 0:
        raise ValueError("camera_fy must be positive")
    if midas_rel_depth_at_ref <= 0:
        raise ValueError("midas_rel_depth_at_ref must be positive")
    ref_depth_m = reference_depth_from_height(
        reference_height_m, reference_pixel_height, camera_fy
    )
    scale_a = ref_depth_m * midas_rel_depth_at_ref
    return scale_a


def apply_calibration(
    midas_relative_depth_map: np.ndarray, calibration_factor: float
) -> np.ndarray:
    """Convert a 2D inverse-depth map to metric depth."""
    if not isinstance(midas_relative_depth_map, np.ndarray):
        raise TypeError(
            f"midas_relative_depth_map must be a numpy.ndarray, got {type(midas_relative_depth_map).__name__}"
        )
    if midas_relative_depth_map.ndim != 2:
        raise ValueError(
            f"midas_relative_depth_map must be 2‑D, got {midas_relative_depth_map.ndim}‑D array"
        )
    if midas_relative_depth_map.size == 0:
        raise ValueError("midas_relative_depth_map cannot be empty")
    if not isinstance(calibration_factor, (int, float, np.integer, np.floating)):
        raise TypeError(
            f"calibration_factor must be numeric, got {type(calibration_factor).__name__}"
        )
    if not np.isfinite(calibration_factor) or calibration_factor <= 0:
        raise ValueError("calibration_factor must be positive and finite")
    return metric_depth_from_midas(midas_relative_depth_map, calibration_factor)
