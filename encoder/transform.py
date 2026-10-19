# OWNER: Gopal
"""8x8 DCT-II / inverse DCT and zig-zag coefficient ordering."""

from __future__ import annotations

import numpy as np


def dct2_blocks(blocks: np.ndarray) -> np.ndarray:
    """
    Input:  blocks - float array (..., 8, 8), ALREADY level-shifted by the caller
            (pixel - LEVEL_SHIFT). This function never shifts.
    Output: float64 array (..., 8, 8), orthonormal 2D DCT-II of each block.
    """
    raise NotImplementedError


def idct2_blocks(coeffs: np.ndarray) -> np.ndarray:
    """
    Input:  coeffs - float array (..., 8, 8).
    Output: float64 array (..., 8, 8), inverse 2D DCT (exact inverse of dct2_blocks).
    """
    raise NotImplementedError


def zigzag(blocks: np.ndarray) -> np.ndarray:
    """
    Input:  blocks - array (..., 8, 8).
    Output: array (..., 64) in JPEG zig-zag order (lib.config.ZIG_ZAG_ORDER).
    """
    raise NotImplementedError


def inverse_zigzag(vectors: np.ndarray) -> np.ndarray:
    """
    Input:  vectors - array (..., 64) in zig-zag order.
    Output: array (..., 8, 8); exact inverse of zigzag.
    """
    raise NotImplementedError
