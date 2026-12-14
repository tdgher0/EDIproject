"""Compare calibration sensitivity with the historical wall-area reference."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibration_validation.area_sensitivity import report_sensitivity


if __name__ == "__main__":
    reference = pd.read_csv("outputs/validation/wall_area_validation_threshold_080.csv")
    selected = reference[(reference["gt_contains_wall"] == True) & (reference["pred_contains_wall"] == True)]
    report_sensitivity(selected.drop_duplicates("index"), "gt_area")
