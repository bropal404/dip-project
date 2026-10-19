# OWNER: Gopal
"""Decoder outputs: display with matplotlib, save as BMP."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def show_image(rgb: np.ndarray, title: str = "") -> None:
    """
    Input:  rgb - uint8 (H, W, 3); title - window/axes title.
    Output: none; opens a matplotlib window (no axes, 1:1 aspect).
    """
    raise NotImplementedError


def save_bmp(rgb: np.ndarray, path: str | Path) -> Path:
    """
    Input:  rgb - uint8 (H, W, 3); path - output .bmp path.
    Output: path of the written 24-bit BMP.
    """
    raise NotImplementedError
