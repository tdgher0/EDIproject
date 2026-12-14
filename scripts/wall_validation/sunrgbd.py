"""Decode metric depth and read the SUN RGB-D scene metadata."""
import numpy as np
from scipy.io import loadmat


def load_metadata(path):
    return loadmat(str(path))["SUNRGBDMeta"][0]


def convert_depth(raw_depth):
    """Rotate the packed 16-bit depth, convert to metres and cap at 8 m."""
    packed = np.asarray(raw_depth, dtype=np.uint16)
    depth = ((packed >> 3) | (packed << 13)).astype(np.float32) / 1000.0
    return np.minimum(depth, 8.0, out=depth)
