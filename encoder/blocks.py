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
    raise NotImplementedError


def crop(plane: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Input:  plane - array (H', W') or (H', W', C); target height/width <= H', W'.
    Output: plane[:height, :width] (padding removed).
    """
    raise NotImplementedError


def split_blocks(plane: np.ndarray, block: int = 8) -> np.ndarray:
    """
    Input:  plane - array (H', W'), both divisible by block.
    Output: array (H'/block, W'/block, block, block); blocks[i, j] is the block at row i, col j.
            Raise ValueError if dimensions are not divisible.
    """
    raise NotImplementedError


def merge_blocks(blocks: np.ndarray) -> np.ndarray:
    """
    Input:  blocks - array (nby, nbx, b, b).
    Output: array (nby*b, nbx*b); exact inverse of split_blocks.
    """
    raise NotImplementedError
