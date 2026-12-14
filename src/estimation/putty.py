"""Estimate putty quantity in kilograms and calculate its cost."""
from .material_cost import material_cost

__all__ = ["putty_cost"]


def putty_cost(
    area_m2: float,
    coats: float,
    coverage_m2_per_kg: float,
    price_per_kg: float,
    wastage_percent: float = 0.0,
) -> tuple[float, float]:
    """Apply coverage and wastage to the requested coats, then price the quantity."""
    return material_cost(
        area_m2, coats, coverage_m2_per_kg, price_per_kg, wastage_percent, "kg",
    )
