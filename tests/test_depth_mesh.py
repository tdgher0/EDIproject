"""Check that mesh blocks preserve geometry at shared boundaries."""
import numpy as np
import pytest

from src.measurement.wall_area import calculate_wall_area_from_depth


def test_mesh_counts_triangles_across_row_blocks():
    shape = (300, 4)
    wall = np.ones(shape, dtype=bool)
    depth = np.full(shape, 2.0, dtype=np.float32)
    area = calculate_wall_area_from_depth(wall, depth, 2, 2, 0, 0)
    assert area == pytest.approx(299 * 3)


def test_mesh_rejects_triangles_crossing_depth_jump():
    wall = np.ones((3, 2), dtype=bool)
    depth = np.array([[2, 2], [2, 2], [4, 4]], dtype=np.float64)
    area = calculate_wall_area_from_depth(wall, depth, 2, 2, 0, 0, max_depth_jump=0.025)
    assert area == pytest.approx(1.0)
