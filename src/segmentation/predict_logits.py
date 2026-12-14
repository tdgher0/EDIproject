"""Reuse model weights and preprocessing for wall and opening inference."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.segmentation.model import UNetResNet34


@lru_cache(maxsize=4)
def _load_model(checkpoint, outputs, modified_ns):
    """Keep the checkpoint, architecture and assigned device together."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetResNet34(in_channels=3, out_channels=outputs, pretrained=False).to(device)
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(weights, dict) and "model" in weights:
        weights = weights["model"]
    model.load_state_dict(weights)
    return model.eval(), device


@torch.no_grad()
def predict_logits(image_path, checkpoint_path, outputs, input_size):
    """Decode RGB values, resize the tensor, and retain the original shape."""
    checkpoint = Path(checkpoint_path).resolve()
    model, device = _load_model(checkpoint, outputs, checkpoint.stat().st_mtime_ns)
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device)
    tensor = F.interpolate(tensor, size=input_size, mode="bilinear", align_corners=False)
    return model(tensor), image.shape[:2]
