# OWNER: Ujjwal
"""Colour transform (ITU-R BT.601, full range) and chroma filtering/subsampling."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# Rows give Y, Cb, Cr from R, G, B (JFIF / BT.601 full range). Cb and Cr are offset by 128.
_RGB_TO_YCBCR = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312],
    ],
    dtype=np.float64,
)
_YCBCR_TO_RGB = np.linalg.inv(_RGB_TO_YCBCR)  # exact inverse of the forward matrix
_CHROMA_OFFSET = np.array([0.0, 128.0, 128.0])


def _check_3ch(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected an array of shape (H, W, 3), got {arr.shape}")
    return arr


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """
    Input:  rgb - uint8 or float array (H, W, 3), range 0..255.
    Output: float64 array (H, W, 3) = Y, Cb, Cr (BT.601 full range, Cb/Cr centred at 128).
    """
    rgb = _check_3ch(rgb)
    return rgb @ _RGB_TO_YCBCR.T + _CHROMA_OFFSET


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    """
    Input:  ycbcr - float array (H, W, 3).
    Output: float64 array (H, W, 3) RGB (not clipped; caller clips/rounds).
            Must be the exact inverse of rgb_to_ycbcr.
    """
    ycbcr = _check_3ch(ycbcr)
    return (ycbcr - _CHROMA_OFFSET) @ _YCBCR_TO_RGB.T


def _kernel_3x3(kernel: str, sigma: float) -> np.ndarray:
    if kernel == "box":
        return np.full((3, 3), 1.0 / 9.0)
    if kernel == "gaussian":
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        ax = np.array([-1.0, 0.0, 1.0])
        g = np.exp(-(ax**2) / (2.0 * sigma**2))
        k = np.outer(g, g)
        return k / k.sum()
    raise ValueError(f"unknown chroma kernel {kernel!r}")


def lowpass_chroma(plane: np.ndarray, kernel: str = "gaussian", sigma: float = 1.0) -> np.ndarray:
    """
    Input:  plane  - float array (H, W), one chroma plane.
            kernel - "gaussian" (3x3, sigma from config) or "box" (3x3 mean).
            sigma  - Gaussian sigma (cfg.chroma_sigma); ignored for "box".
    Output: float64 array (H, W), anti-alias filtered (reflect border).
    """
    plane = np.asarray(plane, dtype=np.float64)
    if plane.ndim != 2:
        raise ValueError(f"expected a 2-D plane, got shape {plane.shape}")
    return ndimage.convolve(plane, _kernel_3x3(kernel, sigma), mode="reflect")


def subsample_420(plane: np.ndarray) -> np.ndarray:
    """
    Input:  plane - float array (H, W), already low-pass filtered.
    Output: float64 array (ceil(H/2), ceil(W/2)), decimated 2:1 in each direction.
            Keeps the samples at even row/column indices (top-left of every 2x2 group).
    """
    plane = np.asarray(plane, dtype=np.float64)
    if plane.ndim != 2:
        raise ValueError(f"expected a 2-D plane, got shape {plane.shape}")
    return np.ascontiguousarray(plane[::2, ::2])
