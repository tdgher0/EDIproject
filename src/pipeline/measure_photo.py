"""Integrate calibrated depth over paintable pixels."""
import numpy as np

from src.calibration.scale import apply_calibration
from src.measurement.wall_area import calculate_wall_area_from_depth

from .photo_geometry import photo_geometry


def measure_photo(path, wall_checkpoint, opening_checkpoint, factor, camera, depth_jump):
    """Return measured wall area and the arrays used to inspect the result."""
    geometry = photo_geometry(path, wall_checkpoint, opening_checkpoint)
    metric = apply_calibration(geometry["relative_depth"], factor)
    if not np.any(np.isfinite(metric) & (metric > 0)):
        raise ValueError("Metric depth contains no valid positive values")
    area = calculate_wall_area_from_depth(
        geometry["paintable_mask"], metric, *camera, max_depth_jump=depth_jump,
    )
    return {
        **geometry, "metric_depth": metric, "paintable_area_m2": area,
        "calibration_factor": factor,
    }
