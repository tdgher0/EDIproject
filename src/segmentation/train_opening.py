"""Train the door and window segmentation model."""
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.segmentation.model import UNetResNet34
from src.segmentation.opening_dataset import OpeningSegmentationDataset
from src.segmentation.training.opening_data import IMAGE_SIZE, collate_fn, resize_batch, train_transform
from src.segmentation.training.opening_epoch import opening_epoch

DATA_ROOT = Path("data/processed/sunrgbd_openings")
CHECKPOINT_PATH = Path("models/checkpoints/opening_augmented_best_model.pt")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    training = OpeningSegmentationDataset(DATA_ROOT / "train_split", transform=train_transform)
    validation = OpeningSegmentationDataset(DATA_ROOT / "val")
    train = DataLoader(training, batch_size=4, shuffle=True, collate_fn=collate_fn)
    valid = DataLoader(validation, batch_size=4, shuffle=False, collate_fn=collate_fn)
    model = UNetResNet34(in_channels=3, out_channels=3, pretrained=True).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_iou = 0.0

    for epoch in range(1, 21):
        train_loss, _ = opening_epoch(model, train, criterion, device, optimizer)
        val_loss, (background, door, window) = opening_epoch(model, valid, criterion, device)
        valid_ious = [value for value in (background, door, window) if not math.isnan(value)]
        mean_iou = sum(valid_ious) / len(valid_ious) if valid_ious else float("nan")
        if mean_iou > best_iou:
            best_iou = mean_iou
            torch.save(model.state_dict(), CHECKPOINT_PATH)
            print(f"[Epoch {epoch}] New best mean IoU: {best_iou:.4f} – model checkpoint saved.")
        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
              f" | Bg IoU: {background:.4f} | Door IoU: {door:.4f} | Window IoU: {window:.4f}"
              f" | Mean IoU: {mean_iou:.4f}")


if __name__ == "__main__":
    main()
