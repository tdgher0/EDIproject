"""Compare triangle rejection rates across depth-jump settings."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.wall_validation.sunrgbd import convert_depth
from scripts.wall_validation.triangle_jumps import count_triangles, triangle_jumps
from src.segmentation.inference import predict_wall_mask

THRESHOLDS = (None, 0.25, 0.10, 0.05, 0.025, 0.0125, 0.00625)


def main():
    indices = (ROOT / "outputs/validation/validation_indices_100.txt").read_text().split()
    data = ROOT / "data/raw"
    counts = np.zeros((2, len(THRESHOLDS)), dtype=np.int64)
    for index in map(int, indices):
        with Image.open(data / "sunrgbd_train_depth" / f"{index}.png") as image:
            depth = convert_depth(image)
        with Image.open(data / "sunrgbd_labels" / f"img-{5050 + index:06d}.png") as image:
            truth = np.asarray(image) == 1
        predicted = predict_wall_mask(data / "sunrgbd" / f"img-{index:06d}.jpg",
                                      ROOT / "models/checkpoints/best_model.pt")
        for totals, mask in zip(counts, (truth, predicted)):
            jumps = triangle_jumps(mask, depth)
            totals += [jumps.size, *(np.count_nonzero(jumps <= t) for t in THRESHOLDS[1:])]
        print(f"Processed {index}")

    print("\n   Threshold  GT reject %  Pred reject %    GT accepted    Pred accepted")
    for threshold, gt, predicted in zip(THRESHOLDS, *counts):
        label = "None" if threshold is None else f"{threshold:.5f} m"
        gt_rejected, pred_rejected = (
            100 * (1 - accepted / total) if total else 0.0
            for accepted, total in zip((gt, predicted), counts[:, 0])
        )
        print(f"{label:>12} {gt_rejected:12.2f} {pred_rejected:14.2f} {gt:14,d} {predicted:16,d}")


if __name__ == "__main__":
    main()
