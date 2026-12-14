"""Convert YOLO tensors into the project's detection records."""
import torch.nn.functional as F


def unpack_detections(result, shape, names):
    if result.boxes is None or result.masks is None:
        return []
    boxes = result.boxes.xyxy.detach().cpu().tolist()
    detections = []
    for mask, box, confidence, class_id in zip(
        result.masks.data, boxes, result.boxes.conf.tolist(), result.boxes.cls.tolist(),
    ):
        # Resize on the existing device and transfer only the final Boolean mask.
        resized = F.interpolate(
            mask.detach()[None, None].float(), size=shape, mode="nearest",
        )[0, 0].bool().cpu().numpy()
        class_id = int(class_id)
        detections.append({
            "class_id": class_id, "class_name": str(names[class_id]),
            "confidence": float(confidence), "bbox": tuple(round(value) for value in box),
            "mask": resized,
        })
    return detections
