"""Return the aggregate cost for callers that only need a single total."""
from .labour import labour_cost
from .paint import paint_cost
from .primer import primer_cost
from .putty import putty_cost

__all__ = ["total_cost"]


def total_cost(
    area_m2: float,
    paint_coats: float,
    paint_coverage_m2_per_litre: float,
    paint_price_per_litre: float,
    primer_coats: float,
    primer_coverage_m2_per_litre: float,
    primer_price_per_litre: float,
    putty_coats: float,
    putty_coverage_m2_per_kg: float,
    putty_price_per_kg: float,
    labour_rate_per_m2: float,
    paint_wastage_percent: float = 0.0,
    primer_wastage_percent: float = 0.0,
    putty_wastage_percent: float = 0.0,
) -> float:
    """Sum each material's validated cost and the area-based labour charge."""
    _, paint = paint_cost(
        area_m2, paint_coats, paint_coverage_m2_per_litre,
        paint_price_per_litre, paint_wastage_percent,
    )
    _, primer = primer_cost(
        area_m2, primer_coats, primer_coverage_m2_per_litre,
        primer_price_per_litre, primer_wastage_percent,
    )
    _, putty = putty_cost(
        area_m2, putty_coats, putty_coverage_m2_per_kg,
        putty_price_per_kg, putty_wastage_percent,
    )
    return paint + primer + putty + labour_cost(area_m2, labour_rate_per_m2)
