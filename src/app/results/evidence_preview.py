"""Convert measurement arrays to visual previews for the evidence panel."""
from io import BytesIO

import numpy as np
from PIL import Image


def mask_preview(photo, result, layers):
    """Blend the selected masks into the original RGB photo."""
    with Image.open(BytesIO(photo)) as image:
        preview = np.array(image.convert("RGB"))
    for key, colour in layers:
        mask = result[key]
        preview[mask] = 0.55 * preview[mask] + 0.45 * np.array(colour)
    return preview


def depth_preview(depth):
    """Normalize finite values for display and leave invalid pixels black."""
    finite = np.isfinite(depth)
    values = depth[finite]
    preview = np.zeros(depth.shape, dtype=np.uint8)
    if values.size:
        minimum, maximum = values.min(), values.max()
        if maximum > minimum:
            preview[finite] = ((values - minimum) / (maximum - minimum) * 255).astype(np.uint8)
    return preview
