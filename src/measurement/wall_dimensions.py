"""Calculate the horizontal and vertical spans of a wall in metres."""
import numpy as np

from .backprojection import backproject_wall_points


def _wall_extents(wall_points, *axes):
    if not isinstance(wall_points, np.ndarray):
        raise TypeError("wall_points must be a NumPy array")
    if wall_points.ndim != 2 or wall_points.shape[1] != 3:
        raise ValueError("wall_points must have shape (N, 3)")
    if wall_points.shape[0] < 2:
        raise ValueError("At least two wall points are required")
    if not np.all(np.isfinite(wall_points)):
        raise ValueError("wall_points contains invalid values")
    extents = []
    for axis in axes:
        extent = np.ptp(wall_points[:, axis])
        if extent <= 0:
            dimension = ("width", "height")[axis]
            raise ValueError(f"Unable to calculate a positive wall {dimension}")
        extents.append(float(extent))
    return tuple(extents)


def calculate_wall_width(wall_points: np.ndarray) -> float:
    """Return the range of the wall's X coordinates."""
    return _wall_extents(wall_points, 0)[0]


def calculate_wall_height(wall_points: np.ndarray) -> float:
    """Return the range of the wall's Y coordinates."""
    return _wall_extents(wall_points, 1)[0]


def calculate_wall_dimensions(
    wall_mask: np.ndarray, depth_map: np.ndarray, fx: float, fy: float,
    cx: float, cy: float, rtilt: np.ndarray | None = None,
) -> tuple[float, float]:
    """Backproject once and measure width and height in the resulting frame."""
    points = backproject_wall_points(wall_mask, depth_map, fx, fy, cx, cy, rtilt)
    return _wall_extents(points, 0, 1)
