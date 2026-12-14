"""Project wall pixels into camera-space coordinates in metres."""
import numpy as np

from .validate_depth import validate_depth_inputs


def backproject_wall_points(
    wall_mask: np.ndarray, depth_map: np.ndarray, fx: float, fy: float,
    cx: float, cy: float, rtilt: np.ndarray | None = None,
) -> np.ndarray:
    """Return (x, y, z) points, optionally rotated into gravity alignment."""
    validate_depth_inputs(wall_mask, depth_map, fx, fy, cx, cy)
    if rtilt is not None:
        if not isinstance(rtilt, np.ndarray):
            raise TypeError("rtilt must be a NumPy array")
        if rtilt.shape != (3, 3):
            raise ValueError("rtilt must have shape (3, 3)")
        if not np.all(np.isfinite(rtilt)):
            raise ValueError("rtilt contains invalid values")

    rows, columns = np.nonzero(wall_mask > 0)
    if rows.size == 0:
        raise ValueError("wall_mask contains no wall pixels")
    z = depth_map[rows, columns].astype(np.float64)
    points = np.column_stack(((columns - cx) * z / fx, (rows - cy) * z / fy, z))
    if rtilt is not None:
        points = points @ rtilt.T
    return points.astype(np.float32)
