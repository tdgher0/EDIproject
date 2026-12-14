"""Load wall image and binary mask pairs for training and evaluation."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .paired_images import read_rgb_tensor


class WallSegmentationDataset(Dataset):
    """Read sibling images and masks directories with matching file stems."""

    def __init__(self, root: str | Path, transform=None) -> None:
        super().__init__()
        self.root = Path(root)
        self.images_dir = self.root / "images"
        self.masks_dir = self.root / "masks"
        self.transform = transform
        self.image_paths = sorted(self.images_dir.glob("*.jpg")) + sorted(self.images_dir.glob("*.png"))
        if not self.image_paths:
            raise FileNotFoundError(f"No image files found in {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        mask_path = self.masks_dir / f"{path.stem}.png"
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for image {path}")
        image = read_rgb_tensor(path)
        with Image.open(mask_path) as mask:
            target = torch.from_numpy(np.array(mask.convert("L"))).float()[None] / 255.0
        return self.transform(image, target) if self.transform is not None else (image, target)
