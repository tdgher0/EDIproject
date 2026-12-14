"""Reject invalid pipeline inputs before model inference."""
import numpy as np
import pytest

from src.pipeline.pipeline import run_pipeline

CAMERA = (1059, 529.5, 529.5, 365, 265)


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "image.jpg"
    path.write_bytes(b"placeholder")
    return path


def test_pipeline_rejects_missing_image(tmp_path):
    with pytest.raises(FileNotFoundError):
        run_pipeline(tmp_path / "missing.jpg", *CAMERA)


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("bad_value, error", [("invalid", TypeError), (np.nan, ValueError)])
def test_pipeline_rejects_invalid_numbers(image, index, bad_value, error):
    values = list(CAMERA)
    values[index] = bad_value
    with pytest.raises(error):
        run_pipeline(image, *values)


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("bad_value", [0, -1])
def test_pipeline_rejects_nonpositive_scale_or_focal_length(image, index, bad_value):
    values = list(CAMERA)
    values[index] = bad_value
    with pytest.raises(ValueError):
        run_pipeline(image, *values)


def test_pipeline_rejects_negative_depth_jump(image):
    with pytest.raises(ValueError):
        run_pipeline(image, *CAMERA, max_depth_jump=-0.1)
