"""Use the same preprocessing for wall training and offline evaluation."""
from functools import partial
from pathlib import Path

import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src.segmentation.dataset import WallSegmentationDataset


def read_config(path="configs/model_config.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def resize_pair(image, mask, size):
    image = F.interpolate(image[None], size=size, mode="bilinear", align_corners=False)[0]
    mask = F.interpolate(mask[None], size=size, mode="nearest")[0]
    return image, mask


def wall_loader(config, split, *, batch_size=None, pin_memory=False):
    transform = partial(resize_pair, size=tuple(config["train"]["image_size"]))
    dataset = WallSegmentationDataset(config["data"][split], transform=transform)
    return DataLoader(
        dataset, batch_size=batch_size or config["train"]["batch_size"],
        shuffle=split == "train", num_workers=0, pin_memory=pin_memory,
    )
