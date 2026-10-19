# OWNER: Ujjwal
"""Per-block side information: scale table and class/scale packing.

Shared by encoder (packs) and decoder (unpacks), so it lives in lib/.
Per luma block, raster order: class code (2 bits) + scale index (ceil(log2(n_scales)) bits).
Defaults: n_scales = 16 -> 4-bit index -> 6 bits/block. Last byte padded with 1-bits.
Class codes = lib.config.BlockClass: 0 Flat, 1 EdgeText, 2 Texture (3 reserved/invalid).
ACTIVITY_ONLY mode still writes the class field (all TEXTURE) to keep one layout.

Bits are packed MSB-first (same convention as lib.bitio) with numpy, so this module does
not depend on BitWriter/BitReader.
"""

from __future__ import annotations

import numpy as np

_CLASS_BITS = 2
_N_CLASSES = 3


def _index_bits(n_scales: int) -> int:
    if not (2 <= n_scales <= 256):
        raise ValueError(f"n_scales must be in [2, 256], got {n_scales}")
    return (n_scales - 1).bit_length()


def scale_table(n_scales: int, scale_min: float, scale_max: float) -> np.ndarray:
    """
    Input:  n_scales  - number of quantization levels for the scale (e.g. 16).
            scale_min, scale_max - table endpoints, 0 < scale_min <= scale_max.
    Output: float64 array of shape (n_scales,), log-spaced from scale_min to scale_max.
    """
    _index_bits(n_scales)
    if not (0.0 < scale_min <= scale_max):
        raise ValueError("require 0 < scale_min <= scale_max")
    return np.geomspace(scale_min, scale_max, n_scales)


def index_to_scale(scale_idx: np.ndarray, table: np.ndarray) -> np.ndarray:
    """
    Input:  scale_idx - integer array (nby, nbx), values in [0, len(table)).
            table     - output of scale_table().
    Output: float64 array (nby, nbx) of scale values. Raise ValueError on out-of-range index.
    """
    scale_idx = np.asarray(scale_idx)
    table = np.asarray(table, dtype=np.float64)
    if not np.issubdtype(scale_idx.dtype, np.integer):
        raise ValueError("scale_idx must be an integer array")
    if scale_idx.size and (scale_idx.min() < 0 or scale_idx.max() >= table.size):
        raise ValueError(f"scale index out of range [0, {table.size})")
    return table[scale_idx]


def _bits_msb_first(values: np.ndarray, n_bits: int) -> np.ndarray:
    """(N,) ints -> (N, n_bits) uint8 bits, most significant bit first."""
    shifts = np.arange(n_bits - 1, -1, -1, dtype=np.uint32)
    return ((values.astype(np.uint32)[:, None] >> shifts) & 1).astype(np.uint8)


def _bit_weights(n_bits: int) -> np.ndarray:
    return 1 << np.arange(n_bits - 1, -1, -1, dtype=np.uint32)


def pack_side_info(class_map: np.ndarray, scale_idx: np.ndarray, n_scales: int) -> bytes:
    """
    Input:  class_map - uint8 (nby, nbx), values 0..2.
            scale_idx - uint8 (nby, nbx), values 0..n_scales-1.
            n_scales  - scale table size (determines bits per index).
    Output: packed bytes (raster order, MSB first, final byte padded with 1-bits).
    """
    idx_bits = _index_bits(n_scales)
    class_map = np.asarray(class_map)
    scale_idx = np.asarray(scale_idx)
    if class_map.shape != scale_idx.shape or class_map.ndim != 2:
        raise ValueError(f"expected two equal 2-D maps, got {class_map.shape}, {scale_idx.shape}")
    if class_map.size and (class_map.min() < 0 or class_map.max() >= _N_CLASSES):
        raise ValueError("class codes must be in 0..2")
    if scale_idx.size and (scale_idx.min() < 0 or scale_idx.max() >= n_scales):
        raise ValueError(f"scale indices must be in [0, {n_scales})")
    bits = np.concatenate(
        [
            _bits_msb_first(class_map.reshape(-1), _CLASS_BITS),
            _bits_msb_first(scale_idx.reshape(-1), idx_bits),
        ],
        axis=1,
    ).reshape(-1)
    bits = np.concatenate([bits, np.ones(-bits.size % 8, dtype=np.uint8)])
    return np.packbits(bits).tobytes()


def unpack_side_info(
    data: bytes, n_blocks_y: int, n_blocks_x: int, n_scales: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Input:  data - SIDE INFO bytes from the file.
            n_blocks_y, n_blocks_x - luma block grid size (from padded dimensions).
            n_scales - scale table size.
    Output: (class_map uint8 (nby, nbx), scale_idx uint8 (nby, nbx)).
            Raise ValueError on invalid class code, invalid index, or data of the wrong length.
    """
    idx_bits = _index_bits(n_scales)
    if n_blocks_y < 0 or n_blocks_x < 0:
        raise ValueError("block grid size must be non-negative")
    n_blocks = n_blocks_y * n_blocks_x
    per_block = _CLASS_BITS + idx_bits
    expected = -(-n_blocks * per_block // 8)
    if len(data) < expected:
        raise ValueError(f"side info truncated: need {expected} bytes, got {len(data)}")
    if len(data) > expected:
        raise ValueError(f"side info has {len(data) - expected} unexpected trailing bytes")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: n_blocks * per_block]
    bits = bits.reshape(n_blocks, per_block).astype(np.uint32)
    classes = bits[:, :_CLASS_BITS] @ _bit_weights(_CLASS_BITS)
    indices = bits[:, _CLASS_BITS:] @ _bit_weights(idx_bits)
    if classes.size and classes.max() >= _N_CLASSES:
        raise ValueError("invalid class code 3 in side info")
    if indices.size and indices.max() >= n_scales:
        raise ValueError("scale index out of range in side info")
    shape = (n_blocks_y, n_blocks_x)
    return classes.astype(np.uint8).reshape(shape), indices.astype(np.uint8).reshape(shape)
