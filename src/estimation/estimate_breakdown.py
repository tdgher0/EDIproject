"""Price the measured wall using the material and labour cost functions."""
from .labour import labour_cost
from .paint import paint_cost
from .primer import primer_cost
from .putty import putty_cost


def estimate_breakdown(area, config):
    """Return quantities, individual charges and the total using pipeline keys."""
    result = {}
    costs = []
    for name, calculate, unit, quantity_key in (
        ("paint", paint_cost, "litre", "paint_quantity_l"),
        ("primer", primer_cost, "litre", "primer_quantity_l"),
        ("putty", putty_cost, "kg", "putty_quantity_kg"),
    ):
        settings = config[name]
        quantity, cost = calculate(
            area, settings["coats"], settings[f"coverage_m2_per_{unit}"],
            settings[f"price_per_{unit}"], settings["wastage_percent"],
        )
        result[quantity_key] = quantity
        result[f"{name}_cost"] = cost
        costs.append(cost)
    result["labour_cost"] = labour_cost(area, config["labour"]["rate_per_m2"])
    result["total_cost"] = sum(costs) + result["labour_cost"]
    return result
