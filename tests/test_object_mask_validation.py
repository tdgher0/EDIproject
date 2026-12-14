import numpy as np
import pytest
from src.detection.object_mask import get_object_wall_overlap


def test_missing_detection_mask_raises_key_error():
    wall = np.ones((3, 3), dtype=bool)

    with pytest.raises(KeyError):
        get_object_wall_overlap(
            wall,
            [{"class_id": 0}],
        )


def test_detection_shape_mismatch_raises_value_error():
    wall = np.ones((3, 3), dtype=bool)
    object_mask = np.ones((2, 2), dtype=bool)

    with pytest.raises(ValueError):
        get_object_wall_overlap(
            wall,
            [{"mask": object_mask}],
        )


def test_wall_mask_must_be_2d():
    wall = np.ones((3, 3, 1), dtype=bool)

    with pytest.raises(ValueError):
        get_object_wall_overlap(wall, [])
