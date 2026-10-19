# OWNER: Ujjwal
"""Per-block side information: scale table and class/scale packing.

Shared by encoder (packs) and decoder (unpacks), so it lives in lib/.
Per luma block, raster order: class code (2 bits) + scale index (ceil(log2(n_scales)) bits).
Defaults: n_scales = 16 -> 4-bit index -> 6 bits/block. Last byte padded with 1-bits.
Class codes = lib.config.BlockClass: 0 Flat, 1 EdgeText, 2 Texture (3 reserved/invalid).
ACTIVITY_ONLY mode still writes the class field (all TEXTURE) to keep one layout.
"""

from __future__ import annotations

import numpy as np


def scale_table(n_scales: int, scale_min: float, scale_max: float) -> np.ndarray:
    """
    Input:  n_scales  - number of quantization levels for the scale (e.g. 16).
            scale_min, scale_max - table endpoints, 0 < scale_min <= scale_max.
    Output: float64 array of shape (n_scales,), log-spaced from scale_min to scale_max.
    """
    raise NotImplementedError


def index_to_scale(scale_idx: np.ndarray, table: np.ndarray) -> np.ndarray:
    """
    Input:  scale_idx - integer array (nby, nbx), values in [0, len(table)).
            table     - output of scale_table().
    Output: float64 array (nby, nbx) of scale values. Raise ValueError on out-of-range index.
    """
    raise NotImplementedError


def pack_side_info(class_map: np.ndarray, scale_idx: np.ndarray, n_scales: int) -> bytes:
    """
    Input:  class_map - uint8 (nby, nbx), values 0..2.
            scale_idx - uint8 (nby, nbx), values 0..n_scales-1.
            n_scales  - scale table size (determines bits per index).
    Output: packed bytes (use lib.bitio.BitWriter).
    """
    raise NotImplementedError


def unpack_side_info(
    data: bytes, n_blocks_y: int, n_blocks_x: int, n_scales: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Input:  data - SIDE INFO bytes from the file.
            n_blocks_y, n_blocks_x - luma block grid size (from padded dimensions).
            n_scales - scale table size.
    Output: (class_map uint8 (nby, nbx), scale_idx uint8 (nby, nbx)).
            Raise ValueError on invalid class code or truncated data.
    """
    raise NotImplementedError
