"""Validate an upload and clean up the pipeline's temporary input."""
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from .release_checkpoints import release_checkpoints


ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)


def submit_estimate(upload, options, included):
    """Update session results only after an estimate succeeds."""
    st.session_state.pop("estimate", None)
    try:
        with TemporaryDirectory(prefix="wall-estimate-") as folder:
            photo = Path(folder) / "room-photo"
            photo.write_bytes(upload.getbuffer())
            with st.spinner("Measuring the wall and calculating costs…"):
                from src.pipeline.pipeline import run_pipeline

                wall, opening = release_checkpoints(ROOT / "models/checkpoints")
                result = run_pipeline(
                    photo,
                    wall_checkpoint_path=wall,
                    opening_checkpoint_path=opening,
                    estimation_config_path=ROOT / "configs/estimation_config.yaml",
                    **options,
                )
    except (ValueError, OSError) as error:
        LOGGER.warning("Estimate input or model file could not be read", exc_info=True)
        message = str(error) if isinstance(error, ValueError) else (
            "Check that the photo is readable and the model checkpoints are installed."
        )
        st.error(message)
    except Exception:
        LOGGER.exception("Estimate failed")
        st.error("The estimate failed while running the models. Check the application logs.")
    else:
        st.session_state.estimate = (result, included, upload.getvalue(), options)
