# OWNER: Gopal
"""Decoder outputs: display with matplotlib, save as BMP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def _check_rgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {rgb.dtype} {rgb.shape}")
    return rgb


def show_image(rgb: np.ndarray, title: str = "") -> None:
    """
    Input:  rgb - uint8 (H, W, 3); title - window/axes title.
    Output: none; opens a matplotlib window (no axes, 1:1 aspect).
    """
    import matplotlib.pyplot as plt

    rgb = _check_rgb(rgb)
    fig, ax = plt.subplots()
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()
    ax.set_aspect("equal")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    plt.show()


def save_bmp(rgb: np.ndarray, path: str | Path) -> Path:
    """
    Input:  rgb - uint8 (H, W, 3); path - output .bmp path.
    Output: path of the written 24-bit BMP.
    """
    rgb = _check_rgb(rgb)
    path = Path(path)
    Image.fromarray(rgb).save(path, format="BMP")
    return path
