"""Validate inputs and compute material coverage with a wastage allowance."""
import numpy as np


def material_cost(area_m2, coats, coverage, price, wastage_percent, unit):
    """Return quantity and charge, using the caller's unit in input errors."""
    for name, value, strictly_positive in (
        ("area_m2", area_m2, True),
        ("coats", coats, True),
        (f"coverage_m2_per_{unit}", coverage, True),
        (f"price_per_{unit}", price, False),
        ("wastage_percent", wastage_percent, False),
    ):
        if not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError(f"{name} must be a numeric scalar")
        if not np.isfinite(value) or value < 0 or (strictly_positive and value == 0):
            limit = "positive" if strictly_positive else "non-negative"
            raise ValueError(f"{name} must be a {limit}, finite number")

    quantity = (area_m2 * coats / coverage) * (1 + wastage_percent / 100)
    return quantity, quantity * price
