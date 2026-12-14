"""Check image format and dimensions before showing the upload preview."""
from io import BytesIO

import streamlit as st
from PIL import Image


def preview_room_photo(data):
    """Render a bounded preview and return whether the photo can be submitted."""
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                st.error("Choose a JPEG or PNG photo.")
                return False
            if image.width * image.height > 12_000_000:
                st.error("Choose a photo with at most 12 megapixels.")
                return False
            image.thumbnail((720, 720))
            st.image(image.convert("RGB"), width="stretch")
    except (OSError, Image.DecompressionBombError):
        st.error("This photo could not be read. Try exporting it as a JPEG or PNG.")
        return False
    return True
