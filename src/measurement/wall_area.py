"""Measure a wall in pixels, by uniform scale, or by calibrated depth."""
import numpy as np

from .depth_mesh_area import triangular_mesh_area as _triangular_mesh_area
from .validate_depth import validate_depth_inputs as _validate_depth_inputs


def calculate_wall_pixel_area(wall_mask: np.ndarray) -> int:
    """Count the occupied pixels of a two-dimensional wall mask."""
    if wall_mask.ndim != 2:
        raise ValueError("wall_mask must be a 2D array")
    pixels = np.count_nonzero(wall_mask)
    if pixels <= 0:
        raise ValueError("wall_mask contains no wall pixels")
    return int(pixels)


def calculate_baseline_wall_area(wall_mask: np.ndarray, meters_per_pixel: float) -> float:
    """Apply one uniform physical scale to all wall pixels."""
    if meters_per_pixel <= 0:
        raise ValueError("meters_per_pixel must be positive")
    return calculate_wall_pixel_area(wall_mask) * meters_per_pixel ** 2


def calculate_wall_area_from_depth(
    wall_mask: np.ndarray,
    depth_map: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    max_depth_jump: float | None = None,
) -> float:
    """Measure square metres by summing adjacent triangles in metric depth."""
    _validate_depth_inputs(wall_mask, depth_map, fx, fy, cx, cy)
    if max_depth_jump is not None and max_depth_jump < 0:
        raise ValueError("max_depth_jump must be non-negative")
    if not np.any(wall_mask > 0):
        raise ValueError("wall_mask contains no wall pixels")
    area = _triangular_mesh_area(wall_mask, depth_map, fx, fy, cx, cy, max_depth_jump)
    if area <= 0:
        raise ValueError("Unable to calculate a positive wall surface area")
    return area
