"""Inpaint detected object regions."""
import cv2
import numpy as np


def inpaint_object(
    image: np.ndarray,
    mask: np.ndarray,
    radius: int = 3,
) -> np.ndarray:
    """Fill an RGB uint8 image inside the mask using Telea inpainting."""
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image must be a numpy.ndarray, got {type(image).__name__}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must have shape (H, W, 3), got {image.shape}")
    if image.dtype != np.uint8:
        raise TypeError(f"image dtype must be np.uint8, got {image.dtype}")
    if not isinstance(mask, np.ndarray):
        raise TypeError(f"mask must be a numpy.ndarray, got {type(mask).__name__}")
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2‑D, got {mask.ndim}‑D array")
    if mask.shape != image.shape[:2]:
        raise ValueError(
            f"mask shape {mask.shape} does not match image height/width {image.shape[:2]}"
        )
    if mask.dtype != np.bool_:
        if not np.issubdtype(mask.dtype, np.integer):
            raise TypeError(
                f"mask dtype must be bool or an integer type, got {mask.dtype}"
            )
        mask_bool = mask.astype(bool)
    else:
        mask_bool = mask
    mask_uint8 = (mask_bool.astype(np.uint8)) * 255
    if not isinstance(radius, int) or radius <= 0:
        raise ValueError(f"radius must be a positive integer, got {radius}")
    result = cv2.inpaint(image, mask_uint8, radius, cv2.INPAINT_TELEA)
    return result
