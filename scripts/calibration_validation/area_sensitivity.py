"""Measure the impact of changing the calibration factor on wall area."""
from pathlib import Path

from .area_metrics import print_sensitivity

from src.calibration.scale import apply_calibration
from src.measurement.wall_area import calculate_wall_area_from_depth
from src.pipeline.photo_geometry import photo_geometry

CAMERA = (529.5, 529.5, 365.0, 265.0)
DELTAS = (-20, -10, -5, 0, 5, 10, 20)


def report_sensitivity(reference, truth_column):
    """Run segmentation and MiDaS once per photo, then test each depth scale."""
    results = {change: [] for change in DELTAS}
    for index, truth in zip(reference["index"], reference[truth_column]):
        path = Path(f"data/raw/sunrgbd/img-{int(index):06d}.jpg")
        try:
            geometry = photo_geometry(
                path, "models/checkpoints/best_model.pt",
                "models/checkpoints/opening_augmented_best_model.pt",
            )
        except (OSError, ValueError) as error:
            print(f"Skipping {index}: {error}")
            continue
        for change in DELTAS:
            try:
                depth = apply_calibration(geometry["relative_depth"], _factor(change))
                area = calculate_wall_area_from_depth(geometry["paintable_mask"], depth, *CAMERA, 0.025)
            except ValueError as error:
                print(f"Skipping {index} at {change:+d}%: {error}")
                continue
            results[change].append((area, truth))

    print_sensitivity(results, _factor)


def _factor(change):
    return 1059.0 * (1 + change / 100.0)
