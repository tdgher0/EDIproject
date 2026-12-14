"""Estimate an opening's area from a calibrated depth map."""
import numpy as np

from .depth_mesh_area import triangular_mesh_area
from .validate_depth import validate_depth_inputs


def calculate_opening_area_from_depth(
    opening_mask: np.ndarray,
    depth_map: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    max_depth_jump: float | None = 0.025,
) -> float:
    """Apply the wall's triangle mesh and its default 25 mm depth filter."""
    validate_depth_inputs(opening_mask, depth_map, fx, fy, cx, cy, mask_name="opening_mask")
    if max_depth_jump is not None and max_depth_jump < 0:
        raise ValueError("max_depth_jump must be non-negative")
    if not np.any(opening_mask > 0):
        raise ValueError("opening_mask contains no opening pixels")
    area = triangular_mesh_area(opening_mask, depth_map, fx, fy, cx, cy, max_depth_jump)
    if area <= 0:
        raise ValueError("Unable to calculate a positive opening area")
    return area
