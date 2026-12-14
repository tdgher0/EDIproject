"""Report quantiles of MiDaS predictions inside annotated training walls."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.depth.midas import load_midas, predict_depth


def main():
    paths = sorted((ROOT / "data/processed/sunrgbd/train_split/images").glob("img-*.jpg"))
    labels = ROOT / "data/raw/sunrgbd_labels"
    midas = load_midas()
    chunks = []
    print(f"Training images: {len(paths)}")
    for step, photo in enumerate(paths, 1):
        number = int(photo.stem.split("-")[-1])
        image = cv2.imread(str(photo))
        mask = cv2.imread(str(labels / f"img-{number + 5050:06d}.png"), cv2.IMREAD_UNCHANGED)
        if image is None or mask is None:
            continue
        prediction = predict_depth(image, *midas)
        valid = (mask == 1) & np.isfinite(prediction) & (prediction > 0)
        if valid.any():
            chunks.append(prediction[valid])
        if step % 500 == 0:
            print(f"Progress: {step}/{len(paths)}")

    if not chunks:
        print("No positive training-wall depth pixels.")
        return
    samples = np.concatenate(chunks)
    print(f"\nPositive wall pixels={len(samples)}\nmin={samples.min()}")
    percentiles = (0.001, 0.01, 0.1, 0.5, 1, 2, 5, 50)
    for p, value in zip(percentiles, np.percentile(samples, percentiles)):
        print(f"p{p}={value}")
    for threshold in (0.001, 0.01, 0.1, 1):
        print(f"Wall pixels <{threshold}: {np.count_nonzero(samples < threshold)}")


if __name__ == "__main__":
    main()
