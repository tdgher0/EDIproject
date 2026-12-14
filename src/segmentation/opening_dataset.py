"""Load opening-mask classes: background (0), door (1), window (2)."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .paired_images import read_rgb_tensor


class OpeningSegmentationDataset(Dataset):
    """Validate aligned image and mask pairs before model training."""

    def __init__(self, root: str | Path, transform=None):
        self.root = Path(root)
        self.transform = transform
        image_dir, mask_dir = self.root / "images", self.root / "masks"
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {image_dir}")
        if not mask_dir.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {mask_dir}")
        images = sorted(image_dir.glob("*.jpg"))
        if not images:
            raise FileNotFoundError(f"No .jpg images found in {image_dir}")
        self.samples = [(path, mask_dir / f"{path.stem}.png") for path in images]
        for path, mask in self.samples:
            if not mask.exists():
                raise FileNotFoundError(f"Missing mask for image {path.name}: expected {mask.name}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, mask_path = self.samples[idx]
        image = read_rgb_tensor(path)
        with Image.open(mask_path) as mask:
            labels = np.array(mask, dtype=np.uint8)
        if np.any(labels > 2):
            raise ValueError(f"Mask {mask_path.name} contains values outside 0, 1, 2")
        if tuple(image.shape[1:]) != labels.shape:
            raise ValueError(f"Size mismatch between image {path.name} and mask {mask_path.name}")
        target = torch.from_numpy(labels.astype(np.int64))
        return self.transform(image, target) if self.transform is not None else (image, target)
