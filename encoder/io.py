# OWNER: Ujjwal
"""Input standardization: any image file -> RGB uint8 array / BMP."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """
    Input:  path - any Pillow-readable image (PNG, JPEG, BMP, TIFF, ...).
    Output: uint8 array (H, W, 3) RGB.
            Alpha is composited on white; grayscale is replicated to 3 channels;
            16-bit is scaled to 8-bit. Raise ValueError for unreadable / empty images.
    """
    raise NotImplementedError


def to_bmp(src: str | Path, dst: str | Path) -> Path:
    """
    Input:  src - any input image path; dst - output .bmp path.
    Output: path of the written 24-bit RGB BMP (the standardized input).
    """
    raise NotImplementedError
