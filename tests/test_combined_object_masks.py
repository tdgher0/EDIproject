import numpy as np
from src.detection.object_mask import get_object_wall_overlap


def test_multiple_object_masks_are_combined():
    wall = np.ones((3, 3), dtype=bool)
    object_1 = np.zeros((3, 3), dtype=bool)
    object_1[0, 0] = True
    object_2 = np.zeros((3, 3), dtype=bool)
    object_2[2, 2] = True
    result = get_object_wall_overlap(wall, [{'mask': object_1}, {'mask': object_2}])
    expected = np.zeros((3, 3), dtype=bool)
    expected[0, 0] = True
    expected[2, 2] = True
    assert np.array_equal(result, expected)


def test_objects_outside_wall_are_ignored():
    wall = np.zeros((3, 3), dtype=bool)
    wall[1, 1] = True
    object_mask = np.ones((3, 3), dtype=bool)
    result = get_object_wall_overlap(wall, [{'mask': object_mask}])
    expected = np.zeros((3, 3), dtype=bool)
    expected[1, 1] = True
    assert np.array_equal(result, expected)


def test_empty_detections_return_empty_mask():
    wall = np.ones((3, 3), dtype=bool)
    result = get_object_wall_overlap(wall, [])
    assert result.dtype == bool
    assert not np.any(result)
