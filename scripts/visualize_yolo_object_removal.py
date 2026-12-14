"""Export diagnostic panels for YOLO detections overlapping the wall."""
import sys
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.wall_validation.object_overlays import object_removal_sheet
from src.detection.object_mask import remove_objects_from_wall
from src.detection.yolo import YOLODetector
from src.segmentation.inference import predict_wall_mask

INDICES = (57, 71, 965, 2020, 2486, 2642, 3145, 3499, 4502, 4854, 4926, 5059)


def main():
    output = Path("outputs/validation/yolo_object_removal")
    output.mkdir(parents=True, exist_ok=True)
    detector = YOLODetector()
    for index in INDICES:
        path = Path(f"data/raw/sunrgbd/img-{index:06d}.jpg")
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise FileNotFoundError(f"Cannot read {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        wall = predict_wall_mask(path)
        detections = detector.predict(bgr)
        usable = remove_objects_from_wall(wall, detections)
        overlap = wall & ~usable
        sheet = object_removal_sheet(rgb, wall, detections, overlap)
        Image.fromarray(sheet).save(output / f"img-{index:06d}_yolo_removal.jpg")
        print(f"{index}: detections={len(detections)}, wall={wall.sum()}, "
              f"object_overlap={overlap.sum()}, usable={usable.sum()}")
    print(f"\nSaved diagnostic images to: {output}")


if __name__ == "__main__":
    main()
