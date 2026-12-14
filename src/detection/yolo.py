"""Run YOLO instance segmentation and return full-size object masks."""
import numpy as np
import torch
from ultralytics import YOLO

from .yolo_detections import unpack_detections


class YOLODetector:
    """Keep reusable model weights and prediction settings on one device."""

    def __init__(
        self, model_path: str = "yolo11n-seg.pt",
        confidence: float = 0.25, device: str | None = None,
    ) -> None:
        self.confidence = confidence
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLO(model_path)
        self.model.to(self.device)

    def predict(self, image: np.ndarray) -> list[dict]:
        """Return class, confidence, bounding box and mask for each instance."""
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a NumPy array")
        if image.ndim != 3:
            raise ValueError("image must have shape (H, W, C)")
        result = self.model.predict(
            source=image, conf=self.confidence, device=self.device, verbose=False,
        )[0]
        return unpack_detections(result, image.shape[:2], self.model.names)
