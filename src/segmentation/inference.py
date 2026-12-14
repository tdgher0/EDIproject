"""Predict a binary wall mask at the input photo's resolution."""
from pathlib import Path

import torch
import torch.nn.functional as F

from src.segmentation.inference_config import load_image_size as _load_image_size
from src.segmentation.predict_logits import predict_logits

__all__ = ["predict_wall_mask"]

# Chosen using downstream wall area error. Validation scripts can override it.
WALL_PROBABILITY_THRESHOLD = 0.8
DEFAULT_CHECKPOINT = "models/checkpoints/best_model.pt"
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs/model_config.yaml"


def predict_wall_mask(image_path, checkpoint_path=DEFAULT_CHECKPOINT, *, threshold=None):
    """Threshold resized model logits before restoring the original dimensions."""
    logits, shape = predict_logits(image_path, checkpoint_path, 1, _load_image_size(DEFAULT_CONFIG))
    cutoff = WALL_PROBABILITY_THRESHOLD if threshold is None else threshold
    binary = torch.sigmoid(logits) > cutoff
    mask = F.interpolate(binary.float(), size=shape, mode="nearest")
    return mask[0, 0].cpu().numpy().astype(bool)


if __name__ == "__main__":
    from src.segmentation.wall_mask_cli import main

    main(predict_wall_mask, DEFAULT_CHECKPOINT)
