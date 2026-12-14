"""Check mask alignment, camera intrinsics and metric depths."""
import numpy as np


def validate_depth_inputs(wall_mask, depth_map, fx, fy, cx, cy, *, mask_name="wall_mask"):
    if not isinstance(wall_mask, np.ndarray):
        raise TypeError(f"{mask_name} must be a NumPy array")
    if not isinstance(depth_map, np.ndarray):
        raise TypeError("depth_map must be a NumPy array")
    if wall_mask.ndim != 2:
        raise ValueError(f"{mask_name} must be a 2D array")
    if depth_map.ndim != 2:
        raise ValueError("depth_map must be a 2D array")
    if wall_mask.shape != depth_map.shape:
        raise ValueError(f"{mask_name} and depth_map must have the same shape")
    if not np.isfinite(fx) or fx <= 0:
        raise ValueError("fx must be positive and finite")
    if not np.isfinite(fy) or fy <= 0:
        raise ValueError("fy must be positive and finite")
    if not np.all(np.isfinite(depth_map)):
        raise ValueError("depth_map contains invalid values")
    if np.any(depth_map <= 0):
        raise ValueError("depth_map must contain positive metric depths")
    if not np.isfinite(cx):
        raise ValueError("cx must be finite")
    if not np.isfinite(cy):
        raise ValueError("cy must be finite")
