"""Backproject metric depth and sum triangles in memory-bounded row blocks."""
import numpy as np

_BLOCK_ROWS = 128


def triangular_mesh_area(mask, depth, fx, fy, cx, cy, max_depth_jump):
    height, width = depth.shape
    x = np.arange(width, dtype=np.float32) - cx
    total = 0.0
    for start in range(0, height - 1, _BLOCK_ROWS):
        # Include one shared row so triangles crossing block boundaries are counted.
        stop = min(start + _BLOCK_ROWS + 1, height)
        source = depth[start:stop]
        z = source.astype(np.float32, copy=False)
        y = np.arange(start, stop, dtype=np.float32)[:, None] - cy
        points = np.stack((x * z / fx, y * z / fy, z), axis=-1)
        region = mask[start:stop] > 0
        p00, p01, p10, p11 = _corners(points)
        m00, m01, m10, m11 = _corners(region)
        z00, z01, z10, z11 = _corners(source)
        total += _triangle_area(p00, p01, p10, m00 & m01 & m10, (z00, z01, z10), max_depth_jump)
        total += _triangle_area(p01, p10, p11, m01 & m10 & m11, (z01, z10, z11), max_depth_jump)
    return total


def _corners(grid):
    return grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]


def _triangle_area(a, b, c, valid, depths, max_jump):
    """Calculate cross products only for triangles that pass the mask and depth filters."""
    if max_jump is not None:
        z1, z2, z3 = (z[valid] for z in depths)
        jump = np.maximum(np.maximum(z1, z2), z3) - np.minimum(np.minimum(z1, z2), z3)
        valid[valid] = jump <= max_jump
    origin = a[valid]
    cross = np.cross(b[valid] - origin, c[valid] - origin)
    return 0.5 * float(np.linalg.norm(cross, axis=-1).sum(dtype=np.float64))
