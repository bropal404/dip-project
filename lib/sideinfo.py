# OWNER: Ujjwal
"""Per-block side information: scale table and class/scale packing.

Shared by encoder (packs) and decoder (unpacks), so it lives in lib/.
Per luma block, raster order: class code (2 bits) + scale index (ceil(log2(n_scales)) bits).
Defaults: n_scales = 16 -> 4-bit index -> 6 bits/block. Last byte padded with 1-bits.
Class codes = lib.config.BlockClass: 0 Flat, 1 EdgeText, 2 Texture (3 reserved/invalid).
ACTIVITY_ONLY mode still writes the class field (all TEXTURE) to keep one layout.

Bits are packed MSB-first (same convention as lib.bitio) with numpy, so this module does
not depend on BitWriter/BitReader.

Format v2 adds two options, selected by header flags (lib.format):

  FLAG_DIRECTIONAL - every EdgeText block also carries a direction (lib.config.EdgeDirection,
      0..2). Raw coding appends 2 bits per EdgeText block (raster order) after the
      class/scale bytes, in their own byte-aligned run padded with 1-bits.
  FLAG_CONTEXT_SIDE_INFO - all fields are coded with the adaptive arithmetic coder in
      lib/arith.py, in raster order, per block:
        class      context = (left class, top class), 9 contexts (missing neighbour = Flat)
        scale idx  coded as (idx - MED(left, top, top-left)) mod n_scales, the JPEG-LS /
                   LOCO-I median predictor; context = this block's class (3 contexts)
        direction  EdgeText blocks only; context = previous EdgeText block's direction
encode_side_info() / decode_side_info() are the entry points for both layouts.
"""

from __future__ import annotations

import numpy as np

from lib.arith import AdaptiveModel, ArithmeticDecoder, ArithmeticEncoder
from lib.format import FLAG_CONTEXT_SIDE_INFO, FLAG_DIRECTIONAL

_EDGE_TEXT = 1  # lib.config.BlockClass.EDGE_TEXT (lib.config imports lib.format; avoid a cycle)
_N_DIRECTIONS = 3
_DIR_BITS = 2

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


# ---------------------------------------------------------------------------
# Format v2: directions and context (arithmetic) coding
# ---------------------------------------------------------------------------


def _check_directions(class_map: np.ndarray, direction_map: np.ndarray) -> np.ndarray:
    direction_map = np.asarray(direction_map)
    if direction_map.shape != class_map.shape:
        raise ValueError(f"direction_map {direction_map.shape} != class_map {class_map.shape}")
    if direction_map.size and (direction_map.min() < 0 or direction_map.max() >= _N_DIRECTIONS):
        raise ValueError("direction codes must be in 0..2")
    return direction_map


def _pack_raw_directions(class_map: np.ndarray, direction_map: np.ndarray) -> bytes:
    values = direction_map[class_map == _EDGE_TEXT].astype(np.uint32)
    bits = _bits_msb_first(values, _DIR_BITS).reshape(-1)
    bits = np.concatenate([bits, np.ones(-bits.size % 8, dtype=np.uint8)])
    return np.packbits(bits).tobytes()


def _unpack_raw_directions(data: bytes, class_map: np.ndarray) -> np.ndarray:
    edge = class_map == _EDGE_TEXT
    n = int(edge.sum())
    expected = -(-n * _DIR_BITS // 8)
    if len(data) != expected:
        raise ValueError(f"direction field is {len(data)} bytes, expected {expected}")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[: n * _DIR_BITS]
    values = bits.reshape(n, _DIR_BITS).astype(np.uint32) @ _bit_weights(_DIR_BITS)
    if values.size and values.max() >= _N_DIRECTIONS:
        raise ValueError("invalid direction code 3 in side info")
    direction_map = np.zeros(class_map.shape, dtype=np.uint8)
    direction_map[edge] = values
    return direction_map


def _med_predict(scale_idx: np.ndarray, y: int, x: int) -> int:
    """JPEG-LS median edge detector on already-coded neighbours."""
    if y == 0 and x == 0:
        return 0
    if y == 0:
        return int(scale_idx[y, x - 1])
    if x == 0:
        return int(scale_idx[y - 1, x])
    a, b, c = int(scale_idx[y, x - 1]), int(scale_idx[y - 1, x]), int(scale_idx[y - 1, x - 1])
    if c >= max(a, b):
        return min(a, b)
    if c <= min(a, b):
        return max(a, b)
    return a + b - c


class _ContextModels:
    def __init__(self, n_scales: int) -> None:
        self.n_scales = n_scales
        self.cls = [AdaptiveModel(_N_CLASSES) for _ in range(_N_CLASSES * _N_CLASSES)]
        self.scale = [AdaptiveModel(n_scales) for _ in range(_N_CLASSES)]
        self.direction = [AdaptiveModel(_N_DIRECTIONS) for _ in range(_N_DIRECTIONS)]


def _class_context(class_map: np.ndarray, y: int, x: int) -> int:
    left = int(class_map[y, x - 1]) if x > 0 else 0
    top = int(class_map[y - 1, x]) if y > 0 else 0
    return left * _N_CLASSES + top


def _pack_context(
    class_map: np.ndarray, scale_idx: np.ndarray, n_scales: int, direction_map: np.ndarray | None
) -> bytes:
    models = _ContextModels(n_scales)
    enc = ArithmeticEncoder()
    prev_dir = 0
    nby, nbx = class_map.shape
    for y in range(nby):
        for x in range(nbx):
            cls = int(class_map[y, x])
            enc.encode(cls, models.cls[_class_context(class_map, y, x)])
            residual = (int(scale_idx[y, x]) - _med_predict(scale_idx, y, x)) % n_scales
            enc.encode(residual, models.scale[cls])
            if direction_map is not None and cls == _EDGE_TEXT:
                d = int(direction_map[y, x])
                enc.encode(d, models.direction[prev_dir])
                prev_dir = d
    return enc.finish()


def _unpack_context(
    data: bytes, nby: int, nbx: int, n_scales: int, directional: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    models = _ContextModels(n_scales)
    dec = ArithmeticDecoder(data)
    class_map = np.zeros((nby, nbx), dtype=np.uint8)
    scale_idx = np.zeros((nby, nbx), dtype=np.uint8)
    direction_map = np.zeros((nby, nbx), dtype=np.uint8) if directional else None
    prev_dir = 0
    for y in range(nby):
        for x in range(nbx):
            cls = dec.decode(models.cls[_class_context(class_map, y, x)])
            class_map[y, x] = cls
            residual = dec.decode(models.scale[cls])
            scale_idx[y, x] = (_med_predict(scale_idx, y, x) + residual) % n_scales
            if direction_map is not None and cls == _EDGE_TEXT:
                prev_dir = dec.decode(models.direction[prev_dir])
                direction_map[y, x] = prev_dir
    dec.check_end()
    return class_map, scale_idx, direction_map


def encode_side_info(
    class_map: np.ndarray,
    scale_idx: np.ndarray,
    n_scales: int,
    coding: str = "raw",
    direction_map: np.ndarray | None = None,
) -> tuple[bytes, int]:
    """
    Input:  class_map, scale_idx - uint8 (nby, nbx) as for pack_side_info.
            n_scales      - scale table size.
            coding        - "raw" | "context" | "auto" (auto keeps the smaller; ties -> raw).
            direction_map - uint8 (nby, nbx) EdgeDirection codes, or None (no directional
                            mask). Only entries of EdgeText blocks are stored.
    Output: (side-info bytes, header flag bits describing them): FLAG_CONTEXT_SIDE_INFO
            if context coding was used, FLAG_DIRECTIONAL if direction_map was given.
    """
    if coding not in ("raw", "context", "auto"):
        raise ValueError(f"unknown side-info coding {coding!r}")
    raw = pack_side_info(class_map, scale_idx, n_scales)  # validates both maps
    class_map = np.asarray(class_map)
    scale_idx = np.asarray(scale_idx)
    flags = 0
    if direction_map is not None:
        direction_map = _check_directions(class_map, direction_map)
        raw += _pack_raw_directions(class_map, direction_map)
        flags |= FLAG_DIRECTIONAL
    if coding == "raw":
        return raw, flags
    ctx = _pack_context(class_map, scale_idx, n_scales, direction_map)
    if coding == "context" or len(ctx) < len(raw):
        return ctx, flags | FLAG_CONTEXT_SIDE_INFO
    return raw, flags


def decode_side_info(
    data: bytes, n_blocks_y: int, n_blocks_x: int, n_scales: int, flags: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Input:  data - SIDE INFO bytes; luma block grid; n_scales; header flags.
    Output: (class_map uint8, scale_idx uint8, direction_map uint8 or None when the
            stream has no FLAG_DIRECTIONAL). Raise ValueError on malformed data.
    """
    directional = bool(flags & FLAG_DIRECTIONAL)
    if flags & FLAG_CONTEXT_SIDE_INFO:
        _index_bits(n_scales)
        if n_blocks_y < 0 or n_blocks_x < 0:
            raise ValueError("block grid size must be non-negative")
        return _unpack_context(data, n_blocks_y, n_blocks_x, n_scales, directional)
    if not directional:
        class_map, scale_idx = unpack_side_info(data, n_blocks_y, n_blocks_x, n_scales)
        return class_map, scale_idx, None
    n_raw = -(-n_blocks_y * n_blocks_x * (_CLASS_BITS + _index_bits(n_scales)) // 8)
    class_map, scale_idx = unpack_side_info(data[:n_raw], n_blocks_y, n_blocks_x, n_scales)
    return class_map, scale_idx, _unpack_raw_directions(data[n_raw:], class_map)
