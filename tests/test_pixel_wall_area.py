import numpy as np
import pytest
from src.measurement.wall_area import calculate_baseline_wall_area, calculate_wall_pixel_area


def test_calculate_wall_pixel_area():
    mask = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    assert calculate_wall_pixel_area(mask) == 2


def test_calculate_wall_pixel_area_requires_2d():
    mask = np.ones((2, 2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        calculate_wall_pixel_area(mask)


def test_calculate_wall_pixel_area_rejects_empty():
    mask = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        calculate_wall_pixel_area(mask)


def test_calculate_baseline_wall_area():
    mask = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    assert calculate_baseline_wall_area(mask, 0.5) == pytest.approx(0.5)


@pytest.mark.parametrize("scale", [0, -0.1])
def test_calculate_baseline_wall_area_rejects_non_positive_scale(scale):
    mask = np.ones((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError):
        calculate_baseline_wall_area(mask, scale)
