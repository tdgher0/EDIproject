"""Run one training or validation pass for binary wall segmentation."""
import torch


def _iou_per_image(pred, target, eps=1e-7):
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = (pred + target).sum(dim=(1, 2, 3)) - intersection
    return intersection / (union + eps)


def iou_score(pred, target, eps=1e-7):
    """Calculate mean per-image IoU for binary mask tensors."""
    return _iou_per_image(pred, target, eps).mean().item()


def wall_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_total = iou_total = 0.0
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            if training:
                loss.backward()
                optimizer.step()
            else:
                # Accumulate only the IoU sum, avoiding retained validation masks.
                iou_total += _iou_per_image((logits.sigmoid() > 0.5).float(), masks).sum().item()
            loss_total += loss.item() * images.shape[0]
    samples = len(loader.dataset)
    return loss_total / samples, iou_total / samples
