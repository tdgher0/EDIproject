"""Measure the prediction and ground truth on the same depth map."""
import numpy as np
from PIL import Image

from src.measurement.wall_area import calculate_wall_area_from_depth
from src.segmentation.inference import predict_wall_mask

from .sunrgbd import convert_depth


def score_scene(index, metadata, data, settings):
    label_index = 5050 + index
    record = metadata[label_index - 1]
    camera = record["K"]
    intrinsics = (camera[0, 0], camera[1, 1], camera[0, 2], camera[1, 2])
    photo = data / "sunrgbd" / f"img-{index:06d}.jpg"
    with Image.open(photo) as image:
        width, height = image.size
    with Image.open(data / "sunrgbd_train_depth" / f"{index}.png") as image:
        depth = convert_depth(image)
    with Image.open(data / "sunrgbd_labels" / f"img-{label_index:06d}.png") as image:
        truth = np.asarray(image) == 1
    predicted = predict_wall_mask(photo, settings.checkpoint, threshold=settings.threshold)
    found_truth, found_prediction = truth.any(), predicted.any()
    expected = estimated = error = percent = None
    if found_truth:
        expected = _area(truth, depth, intrinsics, settings.depth_jump)
        if found_prediction or not settings.count_missed:
            estimated = _area(predicted, depth, intrinsics, settings.depth_jump)
        else:
            estimated = 0.0
        error = abs(estimated - expected)
        percent = error / expected * 100 if expected else 0.0
    return {
        "index": index, "sensor_type": record["sensorType"][0], "width": width, "height": height,
        "pred_area": estimated, "gt_area": expected, "abs_error": error, "pct_error": percent,
        "gt_contains_wall": found_truth, "pred_contains_wall": found_prediction,
    }


def _area(mask, depth, camera, jump):
    return calculate_wall_area_from_depth(mask, depth, *camera, max_depth_jump=jump)
