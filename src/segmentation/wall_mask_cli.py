"""Implement the command-line interface for exporting a wall mask."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main(predict_wall_mask, default_checkpoint):
    parser = argparse.ArgumentParser(description="Run wall segmentation inference.")
    parser.add_argument("image", help="Path to an input image.")
    parser.add_argument("-o", "--output", type=Path, help="Output mask PNG.")
    parser.add_argument("-c", "--checkpoint", default=default_checkpoint)
    args = parser.parse_args()

    mask = predict_wall_mask(args.image, args.checkpoint)
    print(f"Predicted mask shape: {mask.shape}, dtype={mask.dtype}")
    if args.output:
        Image.fromarray(mask.astype(np.uint8) * 255).save(args.output)
        print(f"Mask saved to {args.output}")
