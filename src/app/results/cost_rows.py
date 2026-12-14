"""Explain how quantities and rates contribute to the estimate."""


def cost_rows(result, included, options):
    rows = []
    for material, quantity_key, unit in (
        ("paint", "paint_quantity_l", "L"),
        ("primer", "primer_quantity_l", "L"),
        ("putty", "putty_quantity_kg", "kg"),
    ):
        active = included[material]
        settings = options[f"{material}_overrides"]
        price = settings["price_per_kg" if unit == "kg" else "price_per_litre"]
        rows.append({
            "Item": material.title(),
            "Type": included["paint_type"] if material == "paint" else "",
            "Quantity": f"{result[quantity_key]:.2f} {unit}" if active else "Excluded",
            "Rate (₹)": f"{price:.2f}/{unit}" if active else "",
            "Coats": str(settings["coats"]) if active else "",
            "Wastage": f'{settings["wastage_percent"]:.1f}%' if active else "",
            "Cost (₹)": round(result[f"{material}_cost"], 2),
        })
    rows.append({
        "Item": "Labour", "Type": "", "Quantity": f'{result["paintable_area_m2"]:.2f} m²',
        "Rate (₹)": f'{options["labour_overrides"]["rate_per_m2"]:.2f}/m²',
        "Coats": "", "Wastage": "", "Cost (₹)": round(result["labour_cost"], 2),
    })
    return rows
