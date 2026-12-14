import numpy as np
import pytest
from src.processing.inpainting import inpaint_object


@pytest.mark.parametrize('image', [np.zeros((20, 20), dtype=np.uint8), np.zeros((20, 20, 4), dtype=np.uint8), np.zeros((20, 20, 3), dtype=np.float32)])
def test_inpaint_rejects_invalid_images(image):
    mask = np.zeros((20, 20), dtype=bool)
    with pytest.raises((TypeError, ValueError)):
        inpaint_object(image, mask)


def test_inpaint_rejects_mask_shape_mismatch():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=bool)
    with pytest.raises(ValueError):
        inpaint_object(image, mask)


def test_inpaint_rejects_non_2d_mask():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.zeros((20, 20, 1), dtype=bool)
    with pytest.raises(ValueError):
        inpaint_object(image, mask)


def test_inpaint_rejects_non_integer_non_boolean_mask():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=np.float32)
    with pytest.raises(TypeError):
        inpaint_object(image, mask)


@pytest.mark.parametrize('radius', [0, -1, 1.5, '3'])
def test_inpaint_rejects_invalid_radius(radius):
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=bool)
    with pytest.raises(ValueError):
        inpaint_object(image, mask, radius=radius)
