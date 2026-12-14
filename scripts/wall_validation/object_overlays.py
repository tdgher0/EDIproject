"""Compose a comparison of wall masks and YOLO foreground detections."""
import cv2
import numpy as np


def object_removal_sheet(rgb, wall_mask, detections, object_wall_mask):
    wall = np.zeros_like(rgb)
    wall[wall_mask] = 255
    overlap = rgb.copy()
    overlap[object_wall_mask] = [255, 0, 0]
    objects = rgb.copy()
    for detection in detections:
        contours, _ = cv2.findContours(
            detection["mask"].astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in contours:
            cv2.polylines(objects, [contour], True, (255, 0, 0), 2)
        x1, y1, _, _ = detection["bbox"]
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        cv2.putText(
            objects, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 0, 0), 1, cv2.LINE_AA,
        )
    return np.vstack((np.hstack((rgb, wall)), np.hstack((objects, overlap))))
