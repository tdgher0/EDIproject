"""Stream NYUv2 images and convert the wall labels to binary masks."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

OUTPUT_DIR = Path("data/processed/nyuv2")


def create_wall_mask(semantic_image):
    classes = np.rint(np.asarray(semantic_image) * (40 / 65535)).astype(np.uint8)
    return (classes == 1).astype(np.uint8) * 255


def main(split, num_samples):
    from datasets import load_dataset

    output = OUTPUT_DIR / split
    image_dir, mask_dir = output / "images", output / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("jagennath-hari/nyuv2", split=split, streaming=True)
    count = 0
    for index, sample in enumerate(dataset):
        if 0 < num_samples <= count:
            break
        image_path, mask_path = image_dir / f"{index:05d}.png", mask_dir / f"{index:05d}.png"
        if not (image_path.exists() and mask_path.exists()):
            sample["rgb"].save(image_path)
            Image.fromarray(create_wall_mask(sample["semantic"])).save(mask_path)
        count += 1
    print(f"Processed {count} {split} samples in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--samples", type=int, default=5, help="Use 0 for the entire split.")
    args = parser.parse_args()
    main(args.split, args.samples)
