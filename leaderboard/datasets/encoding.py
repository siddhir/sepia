"""In-memory encoders for synthetic parquet cells; no RNG or quality defaults."""

import io

import numpy as np
from PIL import Image


def png_bytes(array: np.ndarray) -> bytes:
    """PNG bytes of Image.fromarray(array); 2-D uint8 infers mode L."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def jpeg_bytes(array: np.ndarray, *, quality: int) -> bytes:
    """JPEG bytes of Image.fromarray(array) at an explicit quality."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def npy_bytes(array: np.ndarray) -> bytes:
    """np.save bytes of array, including dtype and shape in the header."""
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()
