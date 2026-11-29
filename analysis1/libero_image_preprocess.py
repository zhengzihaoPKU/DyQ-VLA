"""Exact, low-overhead preprocessing for fixed-shape LIBERO camera frames."""

from __future__ import annotations

import numpy as np
from PIL import Image

from analysis1.constants import ENV_IMAGE_SIZE, IMAGE_SIZE


def resize_flipped_libero_camera(image: np.ndarray) -> np.ndarray:
    """Match flip-then-PIL-bilinear while avoiding an intermediate NumPy copy."""

    value = np.asarray(image)
    expected = (ENV_IMAGE_SIZE, ENV_IMAGE_SIZE, 3)
    if value.shape != expected or value.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 LIBERO camera frame {expected}, got "
            f"{value.shape} {value.dtype}"
        )
    rotated = Image.fromarray(value).transpose(Image.Transpose.ROTATE_180)
    resized = rotated.resize((IMAGE_SIZE, IMAGE_SIZE), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized)
