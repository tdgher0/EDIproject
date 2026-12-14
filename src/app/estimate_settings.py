"""Map the workspace form to estimator configuration values."""
from pathlib import Path

import streamlit as st
import yaml

from .material_inputs import material_inputs
from .measurement_inputs import measurement_inputs

ROOT = Path(__file__).resolve().parents[2]
PAINT_TYPES = ("Interior Emulsion", "Exterior Emulsion", "Distemper", "Enamel", "Texture Paint")


@st.cache_data
def estimation_defaults():
    """Read the same material defaults as the pipeline."""
    return yaml.safe_load((ROOT / "configs/estimation_config.yaml").read_text(encoding="utf-8"))


def estimate_settings():
    defaults = estimation_defaults()
    st.subheader("Materials and rates", anchor=False)
    st.caption("Use your supplier’s coverage and local rates.")
    paint_type = st.selectbox("Paint type", PAINT_TYPES)
    _, paint = material_inputs("Paint", "litre", defaults["paint"])
    options = {"paint_overrides": paint}
    included = {"paint": True, "paint_type": paint_type}

    with st.expander("Primer, putty and labour"):
        for name, unit in (("primer", "litre"), ("putty", "kg")):
            included[name], options[f"{name}_overrides"] = material_inputs(
                name.title(), unit, defaults[name],
            )
        options["labour_overrides"] = {"rate_per_m2": st.number_input(
            "Labour rate (₹/m²)", min_value=0.0, value=float(defaults["labour"]["rate_per_m2"]),
        )}
    options.update(measurement_inputs())
    return options, included
