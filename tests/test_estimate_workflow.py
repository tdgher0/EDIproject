"""Exercise the complete pipeline with controlled segmentation and depth."""
import cv2
import numpy as np
import pytest

from src.pipeline import photo_geometry
from src.pipeline.pipeline import run_pipeline


def test_pipeline_excludes_an_opening_and_prices_remaining_wall(monkeypatch, tmp_path):
    image_path = tmp_path / "room.png"
    shape = (3, 3)
    assert cv2.imwrite(str(image_path), np.zeros((*shape, 3), dtype=np.uint8))

    wall = np.ones(shape, dtype=bool)
    door = np.zeros(shape, dtype=bool)
    door[0, 0] = True
    window = np.zeros(shape, dtype=bool)
    relative_depth = np.ones(shape, dtype=np.float32)
    monkeypatch.setattr(photo_geometry, "predict_wall_mask", lambda *a, **kw: wall)
    monkeypatch.setattr(photo_geometry, "predict_opening_masks", lambda *a, **kw: (door, window))
    monkeypatch.setattr(photo_geometry, "load_midas", lambda: (None, None, None))
    monkeypatch.setattr(photo_geometry, "predict_depth", lambda *a: relative_depth)

    result = run_pipeline(
        image_path, 2, 2, 2, 0, 0,
        paint_overrides={"coverage_m2_per_litre": 7.0, "wastage_percent": 0.0},
    )
    assert np.array_equal(result["paintable_mask"], wall & ~door)
    assert result["paintable_area_m2"] == pytest.approx(3.5)
    assert result["paint_quantity_l"] == pytest.approx(1.0)
    assert result["paint_cost"] == pytest.approx(30.0)
    assert result["total_cost"] == pytest.approx(
        30.0 + result["primer_cost"] + result["putty_cost"] + 70.0,
    )
