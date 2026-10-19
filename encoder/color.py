# OWNER: Ujjwal
"""Colour transform (ITU-R BT.601, full range) and chroma filtering/subsampling."""

from __future__ import annotations

import numpy as np


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """
    Input:  rgb - uint8 or float array (H, W, 3), range 0..255.
    Output: float64 array (H, W, 3) = Y, Cb, Cr (BT.601 full range, Cb/Cr centred at 128).
    """
    raise NotImplementedError


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """
    Input:  ycbcr - float array (H, W, 3).
    Output: float64 array (H, W, 3) RGB (not clipped; caller clips/rounds).
            Must be the exact inverse of rgb_to_ycbcr.
    """
    raise NotImplementedError


def lowpass_chroma(plane: np.ndarray, kernel: str = "gaussian") -> np.ndarray:
    """
    Input:  plane  - float array (H, W), one chroma plane.
            kernel - "gaussian" (3x3, sigma from config) or "box" (3x3 mean).
    Output: float64 array (H, W), anti-alias filtered (reflect border).
    """
    raise NotImplementedError


def subsample_420(plane: np.ndarray) -> np.ndarray:
    """
    Input:  plane - float array (H, W), already low-pass filtered.
    Output: float64 array (ceil(H/2), ceil(W/2)), decimated 2:1 in each direction.
    """
    raise NotImplementedError
