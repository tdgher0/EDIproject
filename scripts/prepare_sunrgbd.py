"""Export SUN RGB-D RGB images and binary wall masks."""
import argparse
from pathlib import Path

if __package__:
    from .dataset_prep.sunrgbd_export import export_pairs
    from .dataset_prep.sunrgbd_samples import create_wall_mask, save_pair
else:
    from dataset_prep.sunrgbd_export import export_pairs
    from dataset_prep.sunrgbd_samples import create_wall_mask, save_pair

OUTPUT_DIR = Path("data/processed/sunrgbd")


def process_sample(image_number, split):
    output = OUTPUT_DIR / split
    return save_pair(image_number, split, output / "images", output / "masks", create_wall_mask)


def main(split, num_samples):
    total = 5285 if split == "train" else 5050
    print(f"Preparing SUN RGB-D {split} data...")
    export_pairs(range(1, total + 1), split, num_samples, OUTPUT_DIR / split, create_wall_mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--samples", type=int, default=5, help="Use 0 for the entire split.")
    args = parser.parse_args()
    main(args.split, args.samples)
