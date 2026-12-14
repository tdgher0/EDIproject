"""Select a reproducible validation sample stratified by camera sensor."""
from random import Random

import numpy as np
from PIL import Image

COUNTS = {"kv2": 37, "kv1": 21, "xtion": 32, "realsense": 10}


def is_wall_containing(mask_path):
    with Image.open(mask_path) as mask:
        return bool(np.any(np.asarray(mask) == 1))


def select_by_sensor(metadata, label_dir):
    candidates = {sensor: [] for sensor in COUNTS}
    for index in range(1, 5286):
        raw_sensor = metadata[5050 + index - 1]["sensorType"][0]
        name = raw_sensor.decode("utf-8") if isinstance(raw_sensor, (bytes, bytearray)) else str(raw_sensor)
        name = name.lower()
        label = label_dir / f"img-{5050 + index:06d}.png"
        if name in candidates and label.exists() and is_wall_containing(label):
            candidates[name].append(index)

    generator = Random(42)
    selected = {}
    for sensor, needed in COUNTS.items():
        available = len(candidates[sensor])
        if available < needed:
            raise RuntimeError(f"Not enough walls for '{sensor}': required {needed}, available {available}")
        selected[sensor] = sorted(generator.sample(candidates[sensor], needed))
    return selected
