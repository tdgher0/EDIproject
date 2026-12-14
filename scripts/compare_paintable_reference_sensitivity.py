"""Compare calibration sensitivity with annotated paintable area."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibration_validation.area_sensitivity import report_sensitivity


if __name__ == "__main__":
    reference = pd.read_csv("outputs/validation/paintable_area_gt_reference.csv")
    report_sensitivity(reference, "gt_paintable_area_m2")
