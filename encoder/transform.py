# OWNER: Gopal
"""8x8 DCT-II / inverse DCT and zig-zag coefficient ordering."""

from __future__ import annotations

from typing import Final

import numpy as np
from scipy.fft import dctn, idctn

from lib.config import BLOCK_SIZE, ZIG_ZAG_ORDER

# Flat (row * 8 + col) index of each zig-zag position.
ZIGZAG_FLAT: Final[np.ndarray] = np.array([r * BLOCK_SIZE + c for r, c in ZIG_ZAG_ORDER])


def _check_blocks(a: np.ndarray, name: str) -> None:
    if a.ndim < 2 or a.shape[-2:] != (BLOCK_SIZE, BLOCK_SIZE):
        raise ValueError(f"{name} must have shape (..., 8, 8), got {a.shape}")


def dct2_blocks(blocks: np.ndarray) -> np.ndarray:
    """
    Input:  blocks - float array (..., 8, 8), ALREADY level-shifted by the caller
            (pixel - LEVEL_SHIFT). This function never shifts.
    Output: float64 array (..., 8, 8), orthonormal 2D DCT-II of each block.
    """
    blocks = np.asarray(blocks, dtype=np.float64)
    _check_blocks(blocks, "blocks")
    return dctn(blocks, type=2, axes=(-2, -1), norm="ortho")


def idct2_blocks(coeffs: np.ndarray) -> np.ndarray:
    """
    Input:  coeffs - float array (..., 8, 8).
    Output: float64 array (..., 8, 8), inverse 2D DCT (exact inverse of dct2_blocks).
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    _check_blocks(coeffs, "coeffs")
    return idctn(coeffs, type=2, axes=(-2, -1), norm="ortho")


def zigzag(blocks: np.ndarray) -> np.ndarray:
    """
    Input:  blocks - array (..., 8, 8).
    Output: array (..., 64) in JPEG zig-zag order (lib.config.ZIG_ZAG_ORDER).
    """
    blocks = np.asarray(blocks)
    _check_blocks(blocks, "blocks")
    return blocks.reshape(*blocks.shape[:-2], 64)[..., ZIGZAG_FLAT]


def inverse_zigzag(vectors: np.ndarray) -> np.ndarray:
    """
    Input:  vectors - array (..., 64) in zig-zag order.
    Output: array (..., 8, 8); exact inverse of zigzag.
    """
    vectors = np.asarray(vectors)
    if vectors.ndim < 1 or vectors.shape[-1] != 64:
        raise ValueError(f"vectors must have shape (..., 64), got {vectors.shape}")
    out = np.empty_like(vectors)
    out[..., ZIGZAG_FLAT] = vectors
    return out.reshape(*vectors.shape[:-1], BLOCK_SIZE, BLOCK_SIZE)
