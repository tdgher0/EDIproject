"""Create deterministic 90/10 SUN RGB-D training and validation splits."""
from pathlib import Path
from random import Random
from shutil import copy2

ROOT = Path("data/processed/sunrgbd")
SOURCE_DIR = ROOT / "train"
TRAIN_DIR = ROOT / "train_split"
VAL_DIR = ROOT / "val"
TRAIN_RATIO = 0.90
SEED = 42


def copy_pairs(images, output):
    destination_images, destination_masks = output / "images", output / "masks"
    destination_images.mkdir(parents=True, exist_ok=True)
    destination_masks.mkdir(parents=True, exist_ok=True)
    for image in images:
        mask = f"{image.stem}.png"
        copy2(image, destination_images / image.name)
        copy2(SOURCE_DIR / "masks" / mask, destination_masks / mask)


def main():
    images = sorted((SOURCE_DIR / "images").glob("*.jpg"))
    if not images:
        print("No training images found.")
        return
    Random(SEED).shuffle(images)
    boundary = int(len(images) * TRAIN_RATIO)
    for output, split in ((TRAIN_DIR, images[:boundary]), (VAL_DIR, images[boundary:])):
        copy_pairs(split, output)
        print(f"Copied {len(split)} image-mask pairs to {output}")


if __name__ == "__main__":
    main()
