"""Evaluate the frozen MiDaS calibration with its stricter depth cutoff."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibration_validation.depth_metrics import calculate_metrics
from scripts.calibration_validation.evaluate_depth import evaluate_depth

GLOBAL_FACTOR = 466.490475112
SENSOR_FACTORS = {
    "kv1": 429.630223672, "kv2": 459.631967122,
    "realsense": 515.648760145, "xtion": 480.290219705,
}


def main():
    evaluate_depth(ROOT, GLOBAL_FACTOR, SENSOR_FACTORS, threshold=1.0, frozen=True)


if __name__ == "__main__":
    main()
