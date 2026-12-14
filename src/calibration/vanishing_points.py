"""Estimate a dominant vanishing point from detected lines."""
from typing import Optional

import numpy as np

from .line_intersection import line_intersection
from .line_segments import detect_line_segments


def estimate_vanishing_point(
    lines: np.ndarray,
) -> Optional[tuple[float, float]]:
    """Take the median of finite pairwise line intersections."""
    if len(lines) < 2:
        return None
    intersections = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            point = line_intersection(lines[i], lines[j])
            if point is not None and np.all(np.isfinite(point)):
                intersections.append(point)
    if not intersections:
        return None
    points = np.asarray(intersections, dtype=np.float64)
    return (
        float(np.median(points[:, 0])),
        float(np.median(points[:, 1])),
    )


def estimate_vanishing_points(
    lines: np.ndarray,
) -> list[tuple[float, float]]:
    """Return the dominant vanishing point when present."""
    point = estimate_vanishing_point(lines)
    if point is None:
        return []
    return [point]
