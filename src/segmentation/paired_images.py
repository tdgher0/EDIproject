"""Decode an RGB image as the channel-first tensor used for training."""
import numpy as np
import torch
from PIL import Image


def read_rgb_tensor(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1)
