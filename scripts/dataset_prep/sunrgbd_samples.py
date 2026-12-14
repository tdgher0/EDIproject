"""Pair SUN RGB-D source images with their labels and generate masks."""
from pathlib import Path

import numpy as np
from PIL import Image

RAW = Path("data/raw")


def create_wall_mask(label):
    """Convert SUN RGB-D class 1 to a white wall mask."""
    return (np.asarray(label) == 1).astype(np.uint8) * 255


def create_opening_mask(label):
    """Map SUN RGB-D door and window classes to the training IDs 1 and 2."""
    labels = np.asarray(label)
    mask = np.zeros(labels.shape, dtype=np.uint8)
    mask[labels == 8] = 1
    mask[labels == 9] = 2
    return mask


def save_pair(number, split, image_dir, mask_dir, mask_from_label, *, check_size=False):
    if split not in {"train", "train_split", "val", "test"}:
        raise ValueError(f"Unknown split {split}")
    training = split != "test"
    image_name = f"img-{number:06d}.jpg"
    label_name = f"img-{number + (5050 if training else 0):06d}.png"
    photo = RAW / ("sunrgbd" if training else "sunrgbd_test") / image_name
    label = RAW / "sunrgbd_labels" / label_name
    for kind, path in (("image", photo), ("label", label)):
        if not path.is_file():
            print(f"Missing {kind}: {path.name}")
            return False

    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(photo) as image, Image.open(label) as target:
        if check_size and image.size != target.size:
            raise ValueError(f"Image dimensions {image.size} do not match label {target.size} for {photo.name}")
        mask = mask_from_label(target)
        image.convert("RGB").save(image_dir / image_name)
        Image.fromarray(mask).save(mask_dir / f"img-{number:06d}.png")
    return True
