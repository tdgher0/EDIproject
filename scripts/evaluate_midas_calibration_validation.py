"""Evaluate the baseline MiDaS sensor calibration on the validation split."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibration_validation.depth_metrics import calculate_metrics
from scripts.calibration_validation.evaluate_depth import evaluate_depth

GLOBAL_FACTOR = 466.234398848
SENSOR_FACTORS = {
    "kv1": 429.541674408, "kv2": 459.159053968,
    "realsense": 515.453297307, "xtion": 480.172005251,
}


def main():
    evaluate_depth(ROOT, GLOBAL_FACTOR, SENSOR_FACTORS)


if __name__ == "__main__":
    main()
