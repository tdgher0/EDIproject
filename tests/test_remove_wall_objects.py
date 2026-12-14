import numpy as np
from src.detection.object_mask import remove_objects_from_wall


def test_remove_objects_from_wall():
    wall = np.ones((3, 3), dtype=bool)

    object_mask = np.zeros((3, 3), dtype=bool)
    object_mask[1, 1] = True
    object_mask[2, 2] = True

    result = remove_objects_from_wall(
        wall,
        [{"mask": object_mask}],
    )

    expected = np.ones((3, 3), dtype=bool)
    expected[1, 1] = False
    expected[2, 2] = False

    assert np.array_equal(result, expected)


def test_remove_objects_does_not_remove_non_wall_pixels():
    wall = np.zeros((3, 3), dtype=bool)
    wall[0, 0] = True

    object_mask = np.ones((3, 3), dtype=bool)

    result = remove_objects_from_wall(
        wall,
        [{"mask": object_mask}],
    )

    expected = np.zeros((3, 3), dtype=bool)
    expected[0, 0] = False

    assert np.array_equal(result, expected)
