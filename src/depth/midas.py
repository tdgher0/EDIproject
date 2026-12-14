"""Load MiDaS Small and predict relative depth at the input resolution."""
from functools import lru_cache

import numpy as np
import torch

from .depth_export import save_depth_visualization, save_raw_depth

__all__ = ["load_midas", "predict_depth", "save_depth_visualization", "save_raw_depth"]


@lru_cache(maxsize=1)
def load_midas():
    """Load MiDaS Small and its preprocessing transform once per process."""
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    return model, transforms.small_transform, device


@torch.no_grad()
def predict_depth(image: np.ndarray, model, transform, device: torch.device) -> np.ndarray:
    """Resize the model prediction back to the OpenCV input image's shape."""
    # Preserve the BGR input convention used to fit the current calibration.
    prediction = model(transform(image).to(device))
    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1), size=image.shape[:2], mode="bicubic", align_corners=False,
    )
    return prediction[0, 0].cpu().numpy()
