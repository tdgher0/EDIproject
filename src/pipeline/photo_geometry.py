"""Extract the masks and relative depth shared by measurement workflows."""
import cv2

from src.depth.midas import load_midas, predict_depth
from src.segmentation.inference import predict_wall_mask
from src.segmentation.opening_inference import predict_opening_masks


def photo_geometry(path, wall_checkpoint, opening_checkpoint):
    """Read a photo and identify its wall, openings and relative depth."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError("Unable to read the room photo.")

    wall = predict_wall_mask(path, checkpoint_path=wall_checkpoint)
    door, window = predict_opening_masks(path, checkpoint_path=opening_checkpoint)
    if wall.shape != door.shape or wall.shape != window.shape:
        raise ValueError("Wall and opening masks must have the same shape")
    paintable = wall & ~(door | window)
    if not paintable.any():
        raise ValueError("No paintable wall was detected. Try a clearer photo.")
    return {
        "wall_mask": wall, "door_mask": door, "window_mask": window,
        "paintable_mask": paintable, "relative_depth": predict_depth(image, *load_midas()),
    }
