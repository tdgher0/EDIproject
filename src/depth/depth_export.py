"""Export depth as a normalized preview or preserve the raw values."""
from pathlib import Path

import cv2
import numpy as np


def save_depth_visualization(depth: np.ndarray, output_path: str | Path) -> None:
    """Write a grayscale PNG for inspection."""
    preview = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), preview)


def save_raw_depth(depth: np.ndarray, output_path: str | Path) -> None:
    """Write an unscaled NumPy array for subsequent measurements."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, depth)
