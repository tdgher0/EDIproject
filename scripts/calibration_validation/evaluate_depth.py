"""Compare the global and per-sensor depth calibration presets."""
from collections import defaultdict

import numpy as np
from scipy.io import loadmat

from src.depth.midas import load_midas

from .depth_metrics import print_metrics
from .wall_depth_samples import read_sample


def evaluate_depth(root, global_factor, sensor_factors, *, threshold=0.0, frozen=False):
    photos = sorted((root / "data/processed/sunrgbd/val/images").glob("img-*.jpg"))
    meta_path = root / "SUNRGBDtoolbox/SUNRGBDtoolbox/Metadata/SUNRGBDMeta.mat"
    metadata = loadmat(str(meta_path), squeeze_me=True, struct_as_record=False)["SUNRGBDMeta"]
    print(f"Validation images: {len(photos)}\nMiDaS validity threshold: > {threshold}")
    midas = load_midas()
    by_sensor = defaultdict(list)
    processed = 0
    for photo in photos:
        sample = read_sample(root, photo, threshold, midas)
        if sample is None:
            continue
        number, relative, metric = sample
        sensor = str(getattr(metadata[5050 + number - 1], "sensorType", ""))
        if sensor not in sensor_factors and frozen:
            continue
        if sensor not in sensor_factors:
            raise KeyError(f"No calibration factor for sensor {sensor!r}")
        by_sensor[sensor].append((relative, metric))
        processed += 1
    print(f"\n=== {'FROZEN ' if frozen else ''}VALIDATION RESULTS ===")
    print(f"processed_images={processed}\nskipped_images={len(photos) - processed}")
    if not processed:
        print("No valid wall depth samples.")
        return
    relative, metric = map(np.concatenate, zip(*(sample for group in by_sensor.values() for sample in group)))
    print("\nGLOBAL CALIBRATION")
    print_metrics(global_factor, global_factor / relative, metric)
    print("\nSENSOR-SPECIFIC CALIBRATION")
    for sensor in sorted(by_sensor):
        relative, metric = map(np.concatenate, zip(*by_sensor[sensor]))
        print(f"\nsensor={sensor}")
        print_metrics(sensor_factors[sensor], sensor_factors[sensor] / relative, metric)
