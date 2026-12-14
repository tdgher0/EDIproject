"""Evaluate a wall checkpoint with a configurable probability threshold."""
import argparse
from pathlib import Path

import torch

from src.segmentation.model import UNetResNet34
from src.segmentation.training.wall_data import read_config, wall_loader
from src.segmentation.training.wall_metrics import binary_metrics as _binary_metrics


@torch.no_grad()
def evaluate(model, loader, device, threshold):
    totals = [0.0] * 4
    for inputs, masks in loader:
        prediction = model(inputs.to(device)).sigmoid() > threshold
        metrics = _binary_metrics(prediction[0], masks[0].to(device) > 0.5)
        totals = [total + value for total, value in zip(totals, metrics)]
    print(f"Test samples: {len(loader.dataset)}")
    for name, total in zip(("IoU", "Dice", "Precision", "Recall"), totals):
        print(f"{name}: {total / len(loader.dataset):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/checkpoints/best_model.pt"))
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    config = read_config()
    model_config = config["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetResNet34(
        model_config.get("in_channels", 3), model_config.get("out_channels", 1), pretrained=False,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    evaluate(model.eval(), wall_loader(config, "test", batch_size=1), device, args.threshold)


if __name__ == "__main__":
    main()
