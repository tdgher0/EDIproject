"""Calculate depth discontinuities for each candidate wall triangle."""
import numpy as np


def triangle_jumps(mask, depth):
    wall = mask > 0
    top_left, top_right = wall[:-1, :-1], wall[:-1, 1:]
    bottom_left, bottom_right = wall[1:, :-1], wall[1:, 1:]
    z00, z01 = depth[:-1, :-1], depth[:-1, 1:]
    z10, z11 = depth[1:, :-1], depth[1:, 1:]

    def spread(first, second, third, valid):
        a, b, c = first[valid], second[valid], third[valid]
        return np.maximum(np.maximum(a, b), c) - np.minimum(np.minimum(a, b), c)

    upper = spread(z00, z01, z10, top_left & top_right & bottom_left)
    lower = spread(z01, z10, z11, top_right & bottom_left & bottom_right)
    return np.concatenate((upper, lower))


def count_triangles(mask, depth, threshold):
    """Return candidate, accepted and rejected counts for one threshold."""
    jumps = triangle_jumps(mask, depth)
    accepted = jumps.size if threshold is None else np.count_nonzero(jumps <= threshold)
    return jumps.size, accepted, jumps.size - accepted
