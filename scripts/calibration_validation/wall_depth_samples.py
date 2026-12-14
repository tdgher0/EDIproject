"""Read the wall pixels used in the legacy sensor calibration evaluations."""
import cv2
import numpy as np

from src.depth.midas import predict_depth


def read_sample(root, photo, threshold, midas):
    number = int(photo.stem.split("-")[-1])
    depth_path = root / "data/raw/sunrgbd_train_depth" / f"{number}.png"
    label_path = root / "data/raw/sunrgbd_labels" / f"img-{number + 5050:06d}.png"
    if not depth_path.is_file() or not label_path.is_file():
        return None
    image = cv2.imread(str(photo))
    raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    labels = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
    if image is None or raw_depth is None or labels is None:
        return None

    relative = predict_depth(image, *midas)
    # This benchmark historically uses linear 1/10000 scaling for its input depth.
    metric = raw_depth.astype(np.float32) / 10000.0
    if relative.shape != metric.shape or labels.shape != metric.shape:
        raise ValueError(f"Mismatched image and depth dimensions for {photo.name}")
    valid = ((labels == 1) & np.isfinite(relative) & (relative > threshold)
             & np.isfinite(metric) & (metric > 0) & (metric <= 8))
    if not valid.any():
        return None
    return number, relative[valid].astype(np.float64), metric[valid].astype(np.float64)
