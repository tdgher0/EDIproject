"""Train the binary segmentation model and save the best wall weights."""
from pathlib import Path

import segmentation_models_pytorch as smp
import torch

from src.segmentation.model import UNetResNet34
from src.segmentation.training.wall_data import read_config, wall_loader
from src.segmentation.training.wall_epoch import iou_score, wall_epoch


def main():
    config = read_config()
    settings = config["train"]
    train = wall_loader(config, "train", pin_memory=True)
    validation = wall_loader(config, "val", pin_memory=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = config["model"]
    model = UNetResNet34(
        model_config["in_channels"], model_config["out_channels"],
        model_config.get("pretrained", True),
    ).to(device)
    tversky = smp.losses.TverskyLoss(mode="binary", from_logits=True, alpha=0.7, beta=0.3)
    bce = torch.nn.BCEWithLogitsLoss()

    def criterion(logits, target):
        return tversky(logits, target) + bce(logits, target)

    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    checkpoint = Path("models/checkpoints_tversky/best_model.pt")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0
    for epoch in range(1, settings["epochs"] + 1):
        train_loss, _ = wall_epoch(model, train, criterion, device, optimizer)
        val_loss, val_iou = wall_epoch(model, validation, criterion, device)
        print(f"Epoch {epoch}/{settings['epochs']} | Train loss: {train_loss:.4f}"
              f" | Val loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}")
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), checkpoint)
            print("  * New best model saved")


if __name__ == "__main__":
    main()
