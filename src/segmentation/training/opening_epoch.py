"""Train or validate the three-class opening model for one epoch."""
import torch


def opening_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_total = 0.0
    intersections = [0, 0, 0]
    unions = [0, 0, 0]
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
                _accumulate_overlap(logits.argmax(dim=1), masks, intersections, unions)
            loss_total += loss.item()

    ious = tuple(i / u if u else float("nan") for i, u in zip(intersections, unions))
    return loss_total / len(loader), ious


def _accumulate_overlap(prediction, target, intersections, unions):
    """Accumulate class-level intersection and union before averaging."""
    for label in range(len(unions)):
        predicted, actual = prediction == label, target == label
        intersections[label] += (predicted & actual).sum().item()
        unions[label] += (predicted | actual).sum().item()
