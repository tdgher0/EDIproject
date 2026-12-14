"""Export door and window masks for the existing SUN RGB-D splits."""
import argparse
from pathlib import Path

if __package__:
    from .dataset_prep.sunrgbd_export import export_pairs, load_image_numbers
    from .dataset_prep.sunrgbd_samples import create_opening_mask, save_pair
else:
    from dataset_prep.sunrgbd_export import export_pairs, load_image_numbers
    from dataset_prep.sunrgbd_samples import create_opening_mask, save_pair

ROOT = Path("data/processed")


def process_sample(image_number, split, output_image_dir, output_mask_dir):
    return save_pair(
        image_number, split, output_image_dir, output_mask_dir, create_opening_mask,
        check_size=True,
    )


def main(split, samples):
    source = ROOT / "sunrgbd" / split
    if not source.is_dir():
        raise FileNotFoundError(f"Split directory {source} does not exist")
    export_pairs(
        load_image_numbers(source / "images"), split, samples, ROOT / "sunrgbd_openings" / split,
        create_opening_mask, check_size=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train_split", "val", "test"], required=True)
    parser.add_argument("--samples", type=int, default=0, help="Use 0 for the entire split.")
    args = parser.parse_args()
    main(args.split, args.samples)
