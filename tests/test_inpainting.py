import numpy as np
from src.processing.inpainting import inpaint_object


def test_inpaint_returns_same_shape_and_dtype():
    image = np.full((20, 20, 3), 128, dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=bool)
    mask[9:11, 9:11] = True

    result = inpaint_object(image, mask)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_inpaint_does_not_modify_original_image():
    image = np.full((20, 20, 3), 128, dtype=np.uint8)
    original = image.copy()

    mask = np.zeros((20, 20), dtype=bool)
    mask[9:11, 9:11] = True

    inpaint_object(image, mask)

    assert np.array_equal(image, original)


def test_inpaint_accepts_integer_mask():
    image = np.full((20, 20, 3), 128, dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[9:11, 9:11] = 1

    result = inpaint_object(image, mask)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_inpaint_without_mask_returns_equivalent_image():
    image = np.full((20, 20, 3), 128, dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=bool)

    result = inpaint_object(image, mask)

    assert np.array_equal(result, image)
