"""Load MiDaS Small and predict relative depth at the input resolution."""
from functools import lru_cache
from threading import Lock

import numpy as np
import torch

from .depth_export import save_depth_visualization, save_raw_depth

from .midas_model import build_midas

__all__ = ["load_midas", "predict_depth", "save_depth_visualization", "save_raw_depth"]


_LOAD_LOCK = Lock()


def load_midas():
    """Load MiDaS Small and its preprocessing transform once per process."""
    with _LOAD_LOCK:
        return _load_midas()


@lru_cache(maxsize=1)
def _load_midas():
    model, transform = build_midas()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device).eval(), transform, device

@torch.no_grad()
def predict_depth(image: np.ndarray, model, transform, device: torch.device) -> np.ndarray:
    """Resize the model prediction back to the OpenCV input image's shape."""
    # Preserve the BGR input convention used to fit the current calibration.
    prediction = model(transform(image).to(device))
    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1), size=image.shape[:2], mode="bicubic", align_corners=False,
    )
    return prediction[0, 0].cpu().numpy()
