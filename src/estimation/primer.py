"""Estimate primer quantity in litres and calculate its cost."""
from .material_cost import material_cost

__all__ = ["primer_cost"]


def primer_cost(
    area_m2: float,
    coats: float,
    coverage_m2_per_litre: float,
    price_per_litre: float,
    wastage_percent: float = 0.0,
) -> tuple[float, float]:
    """Apply coverage and wastage to the requested coats, then price the quantity."""
    return material_cost(
        area_m2, coats, coverage_m2_per_litre, price_per_litre, wastage_percent, "litre",
    )
