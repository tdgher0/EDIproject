"""Predict door and window masks using the three-class opening model."""
import torch.nn.functional as F

from src.segmentation.predict_logits import predict_logits

# Training uses 512×512 bilinear inputs and argmax over three classes.
_OPENING_IMAGE_SIZE = (512, 512)


def predict_opening_masks(
    image_path,
    checkpoint_path="models/checkpoints/opening_augmented_best_model.pt",
):
    """Return boolean door (class 1) and window (class 2) masks."""
    logits, shape = predict_logits(image_path, checkpoint_path, 3, _OPENING_IMAGE_SIZE)
    classes = logits.argmax(dim=1, keepdim=True)
    resized = F.interpolate(classes.float(), size=shape, mode="nearest")
    labels = resized[0, 0].cpu().numpy()
    return labels == 1, labels == 2
