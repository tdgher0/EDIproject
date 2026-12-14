"""Run the wall measurement and cost estimation workflow."""
from pathlib import Path

from src.estimation.estimate_breakdown import estimate_breakdown

from .estimate_config import load_estimation_config
from .measure_photo import measure_photo
from .validate_measurement import validate_measurement

__all__ = ["run_pipeline"]


def run_pipeline(
    image_path,
    calibration_factor,
    camera_fx,
    camera_fy,
    camera_cx,
    camera_cy,
    wall_checkpoint_path="models/checkpoints/best_model.pt",
    opening_checkpoint_path="models/checkpoints/opening_augmented_best_model.pt",
    estimation_config_path="configs/estimation_config.yaml",
    max_depth_jump=0.025,
    paint_overrides=None,
    primer_overrides=None,
    putty_overrides=None,
    labour_overrides=None,
):
    """Measure a room photo, then calculate an itemized estimate for its wall."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    camera = (camera_fx, camera_fy, camera_cx, camera_cy)
    validate_measurement(calibration_factor, camera, max_depth_jump)
    config = load_estimation_config(estimation_config_path, {
        "paint": paint_overrides, "primer": primer_overrides,
        "putty": putty_overrides, "labour": labour_overrides,
    })
    measurement = measure_photo(
        image_path, wall_checkpoint_path, opening_checkpoint_path,
        calibration_factor, camera, max_depth_jump,
    )
    return {**measurement, **estimate_breakdown(measurement["paintable_area_m2"], config)}
