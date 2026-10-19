# OWNER: Ujjwal
"""Padding, 8x8 block partitioning, reassembly and cropping."""

from __future__ import annotations

import numpy as np


def pad_to_multiple(plane: np.ndarray, block: int = 8) -> np.ndarray:
    """
    Input:  plane - float array (H, W); block - block size.
    Output: float64 array (H', W') with H', W' the next multiples of block,
            padded by edge replication (avoids artificial edges at the border).
    """
    plane = np.asarray(plane, dtype=np.float64)
    if plane.ndim != 2 or plane.size == 0:
        raise ValueError(f"expected a non-empty 2-D plane, got shape {plane.shape}")
    if block < 1:
        raise ValueError("block must be >= 1")
    h, w = plane.shape
    return np.pad(plane, ((0, -h % block), (0, -w % block)), mode="edge")


def crop(plane: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Input:  plane - array (H', W') or (H', W', C); target height/width <= H', W'.
    Output: plane[:height, :width] (padding removed).
    """
    plane = np.asarray(plane)
    if plane.ndim < 2:
        raise ValueError(f"expected at least 2 dimensions, got shape {plane.shape}")
    if not (0 < height <= plane.shape[0] and 0 < width <= plane.shape[1]):
        raise ValueError(f"cannot crop shape {plane.shape[:2]} to ({height}, {width})")
    return plane[:height, :width]


def split_blocks(plane: np.ndarray, block: int = 8) -> np.ndarray:
    """
    Input:  plane - array (H', W'), both divisible by block.
    Output: array (H'/block, W'/block, block, block); blocks[i, j] is the block at row i, col j.
            Raise ValueError if dimensions are not divisible.
    """
    plane = np.asarray(plane)
    if plane.ndim != 2:
        raise ValueError(f"expected a 2-D plane, got shape {plane.shape}")
    h, w = plane.shape
    if h % block or w % block:
        raise ValueError(f"shape {plane.shape} is not divisible by block size {block}")
    blocks = plane.reshape(h // block, block, w // block, block).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(blocks)


def merge_blocks(blocks: np.ndarray) -> np.ndarray:
    """
    Input:  blocks - array (nby, nbx, b, b).
    Output: array (nby*b, nbx*b); exact inverse of split_blocks.
    """
    blocks = np.asarray(blocks)
    if blocks.ndim != 4 or blocks.shape[2] != blocks.shape[3]:
        raise ValueError(f"expected shape (nby, nbx, b, b), got {blocks.shape}")
    nby, nbx, b, _ = blocks.shape
    return np.ascontiguousarray(blocks.transpose(0, 2, 1, 3).reshape(nby * b, nbx * b))
