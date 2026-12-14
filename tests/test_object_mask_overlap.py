import numpy as np
from src.detection.object_mask import get_object_wall_overlap


def test_get_object_wall_overlap():
    wall = np.array(
        [
            [1, 1, 0],
            [1, 1, 0],
            [0, 0, 0],
        ],
        dtype=bool,
    )

    object_mask = np.array(
        [
            [0, 1, 1],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=bool,
    )

    result = get_object_wall_overlap(
        wall,
        [{"mask": object_mask}],
    )

    expected = np.array(
        [
            [0, 1, 0],
            [0, 1, 0],
            [0, 0, 0],
        ],
        dtype=bool,
    )

    assert np.array_equal(result, expected)
