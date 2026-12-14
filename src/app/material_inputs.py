"""Render matching controls for litre- and kilogram-based materials."""
import streamlit as st


def material_inputs(name, unit, defaults):
    coverage_key = f"coverage_m2_per_{unit}"
    price_key = f"price_per_{unit}"
    with st.container(border=name != "Paint"):
        include = name == "Paint" or st.checkbox(f"Include {name.lower()}", value=True)
        coverage = st.number_input(
            f"{name} coverage (m²/{unit})", min_value=0.01, value=float(defaults[coverage_key]),
            step=0.5, key=f"{name}_coverage",
        )
        price = st.number_input(
            f"{name} price (₹/{unit})", min_value=0.0, value=float(defaults[price_key]),
            key=f"{name}_price",
        )
        # Compact numeric inputs leave room for the photo and estimate.
        coats_column, waste_column = st.columns(2)
        coats = coats_column.number_input(
            f"{name} coats", 1, 5, int(defaults["coats"]), key=f"{name}_coats",
        )
        waste = waste_column.number_input(
            f"{name} wastage (%)", 0.0, 100.0, float(defaults["wastage_percent"]),
            key=f"{name}_waste",
        )
    return include, {
        "coats": coats, coverage_key: coverage,
        price_key: price if include else 0.0,
        "wastage_percent": waste if include else 0.0,
    }
