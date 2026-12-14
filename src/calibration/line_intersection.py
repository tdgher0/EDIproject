"""Compute a perspective-line intersection."""
from typing import Optional

import numpy as np


def line_intersection(
    line1: np.ndarray,
    line2: np.ndarray,
) -> Optional[tuple[float, float]]:
    """Intersect two infinite lines, returning None when parallel."""
    x1, y1, x2, y2 = map(float, line1)
    x3, y3, x4, y4 = map(float, line2)
    denominator = (
        (x1 - x2) * (y3 - y4)
        - (y1 - y2) * (x3 - x4)
    )
    if abs(denominator) < 1e-10:
        return None
    px = (
        (x1 * y2 - y1 * x2) * (x3 - x4)
        - (x1 - x2) * (x3 * y4 - y3 * x4)
    ) / denominator
    py = (
        (x1 * y2 - y1 * x2) * (y3 - y4)
        - (y1 - y2) * (x3 * y4 - y3 * x4)
    ) / denominator
    return px, py
