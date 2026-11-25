# OWNER: Gopal
"""Quantization matrices (fixed / activity-only / class-aware), quantize and dequantize.

The encoder and decoder both build matrices ONLY through build_qmatrices(), from the
header + (class_map, scale_idx), so they cannot drift apart. Every matrix entry is
rounded to a positive integer, so float noise in the scale table cannot desynchronize
encoder and decoder.

Directional EdgeText (format v2, header FLAG_DIRECTIONAL): each EdgeText block also has an
EdgeDirection. Low/mid frequencies are scaled exactly as before. Of the high frequencies,
only those matching the edge direction keep the unscaled quality matrix:
    HORIZONTAL edges (intensity varies along y) -> DCT columns 0..band (vertical frequencies)
    VERTICAL edges   (intensity varies along x) -> DCT rows    0..band (horizontal frequencies)
    MIXED                                       -> all high frequencies (non-directional rule)
Every other high-frequency coefficient gets the block scale, which is where bits are saved.
"""

from __future__ import annotations

import math

import numpy as np

from lib.config import (
    BLOCK_SIZE,
    JPEG_CHROMINANCE_QMATRIX,
    JPEG_LUMINANCE_QMATRIX,
    ZIG_ZAG_ORDER,
    BlockClass,
    EdgeDirection,
)
from lib.format import FLAG_DIRECTIONAL, GuHeader, GuQuantMode, block_grid
from lib.sideinfo import scale_table


def quality_scaled_matrix(base: np.ndarray, quality: int) -> np.ndarray:
    """
    Input:  base - 8x8 JPEG base matrix (luma or chroma); quality - 1..100.
    Output: float64 8x8 matrix scaled by the IJG quality formula, entries clipped to >= 1.
            (Also clipped to <= 255 as in baseline JPEG; quality 50 returns base.)
    """
    base = np.asarray(base, dtype=np.float64)
    if base.shape != (BLOCK_SIZE, BLOCK_SIZE):
        raise ValueError(f"base must be 8x8, got {base.shape}")
    if not (1 <= int(quality) <= 100) or int(quality) != quality:
        raise ValueError(f"quality must be an integer in [1, 100], got {quality}")
    s = 5000.0 / quality if quality < 50 else 200.0 - 2.0 * quality
    return np.clip(np.floor((base * s + 50.0) / 100.0), 1.0, 255.0)


def low_mid_mask(edge_cutoff: int) -> np.ndarray:
    """
    Input:  edge_cutoff - zig-zag index 0..64; positions < edge_cutoff are low/mid frequency.
    Output: bool 8x8 mask in natural (row, col) layout, True on low/mid frequencies.
    """
    if not (0 <= edge_cutoff <= 64):
        raise ValueError(f"edge_cutoff must be in [0, 64], got {edge_cutoff}")
    mask = np.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=bool)
    for r, c in ZIG_ZAG_ORDER[:edge_cutoff]:
        mask[r, c] = True
    return mask


def directional_mask(direction: int, band: int) -> np.ndarray:
    """
    Input:  direction - EdgeDirection code; band - 0..7.
    Output: bool 8x8 mask (natural layout), True on the coefficients a block with this
            direction protects: HORIZONTAL -> columns 0..band, VERTICAL -> rows 0..band,
            MIXED -> every coefficient (the caller intersects with the high-frequency set).
    """
    direction = EdgeDirection(int(direction))
    if not (0 <= band <= 7):
        raise ValueError(f"band must be in [0, 7], got {band}")
    mask = np.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=bool)
    if direction == EdgeDirection.HORIZONTAL:
        mask[:, : band + 1] = True
    elif direction == EdgeDirection.VERTICAL:
        mask[: band + 1, :] = True
    else:
        mask[:] = True
    return mask


def _finalize(q: np.ndarray) -> np.ndarray:
    return np.maximum(np.round(q), 1.0)


def block_qmatrix(
    qbase: np.ndarray,
    block_class: int,
    scale: float,
    header: GuHeader,
    direction: int = EdgeDirection.MIXED,
) -> np.ndarray:
    """
    Input:  qbase       - quality-scaled 8x8 luma matrix.
            block_class - 0 Flat, 1 EdgeText, 2 Texture.
            scale       - per-block scale from the side info.
            header      - gives quant_mode, edge_cutoff and direction_band.
            direction   - EdgeDirection of an EdgeText block (MIXED = non-directional).
    Output: float64 8x8 matrix, integer entries >= 1:
              FIXED          -> qbase
              ACTIVITY_ONLY  -> qbase * scale (all frequencies, class ignored)
              ADAPTIVE       -> Flat/Texture: qbase * scale;
                                EdgeText: qbase * scale on low/mid; on high freqs, qbase
                                where directional_mask(direction) is True, else qbase * scale.
    """
    qbase = np.asarray(qbase, dtype=np.float64)
    if qbase.shape != (BLOCK_SIZE, BLOCK_SIZE):
        raise ValueError(f"qbase must be 8x8, got {qbase.shape}")
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be finite and positive, got {scale}")
    block_class = BlockClass(int(block_class))  # raises ValueError on invalid code

    mode = header.quant_mode
    if mode == GuQuantMode.FIXED:
        return _finalize(qbase)
    if mode == GuQuantMode.ACTIVITY_ONLY or block_class != BlockClass.EDGE_TEXT:
        return _finalize(qbase * scale)
    protected = ~low_mid_mask(header.edge_cutoff) & directional_mask(
        direction, header.direction_band
    )
    return _finalize(np.where(protected, qbase, qbase * scale))


def build_qmatrices(
    header: GuHeader,
    class_map: np.ndarray | None,
    scale_idx: np.ndarray | None,
    direction_map: np.ndarray | None = None,
) -> np.ndarray:
    """
    Input:  header    - GuHeader.
            class_map - uint8 (nby, nbx) or None when quant_mode == FIXED.
            scale_idx - uint8 (nby, nbx) or None when quant_mode == FIXED.
            direction_map - uint8 (nby, nbx) EdgeDirection codes; required iff the header
                        has FLAG_DIRECTIONAL (ignored for non-EdgeText blocks).
    Output: float64 (nby, nbx, 8, 8) per-block luma quantization matrices, where
            (nby, nbx) = lib.format.block_grid(header.height, header.width).
            For FIXED this is a read-only broadcast view of a single matrix.
    """
    grid = block_grid(header.height, header.width)
    qbase = quality_scaled_matrix(JPEG_LUMINANCE_QMATRIX, header.quality)
    if header.quant_mode == GuQuantMode.FIXED:
        return np.broadcast_to(_finalize(qbase), (*grid, BLOCK_SIZE, BLOCK_SIZE))

    if class_map is None or scale_idx is None:
        raise ValueError("class_map and scale_idx are required for adaptive modes")
    class_map = np.asarray(class_map)
    scale_idx = np.asarray(scale_idx)
    if class_map.shape != grid or scale_idx.shape != grid:
        raise ValueError(
            f"class_map {class_map.shape} / scale_idx {scale_idx.shape} must match grid {grid}"
        )
    if class_map.size and (class_map.min() < 0 or class_map.max() > max(BlockClass)):
        raise ValueError("class_map contains invalid class codes")
    if scale_idx.size and (scale_idx.min() < 0 or scale_idx.max() >= header.n_scales):
        raise ValueError("scale_idx out of range for n_scales")

    directional = bool(header.flags & FLAG_DIRECTIONAL)
    if directional:
        if direction_map is None:
            raise ValueError("direction_map is required when the header is directional")
        direction_map = np.asarray(direction_map)
        if direction_map.shape != grid:
            raise ValueError(f"direction_map {direction_map.shape} must match grid {grid}")
        if direction_map.size and (
            direction_map.min() < 0 or direction_map.max() > max(EdgeDirection)
        ):
            raise ValueError("direction_map contains invalid direction codes")
        directions = direction_map.astype(np.intp)
    else:
        directions = np.zeros(grid, dtype=np.intp)
    table = scale_table(header.n_scales, header.scale_min, header.scale_max)
    lut = np.empty(
        (len(BlockClass), len(EdgeDirection), header.n_scales, BLOCK_SIZE, BLOCK_SIZE)
    )
    for cls in BlockClass:
        for d in EdgeDirection:
            for i, s in enumerate(table):
                lut[cls, d, i] = block_qmatrix(qbase, cls, float(s), header, d)
    return lut[class_map.astype(np.intp), directions, scale_idx.astype(np.intp)]


def chroma_qmatrix(quality: int) -> np.ndarray:
    """
    Input:  quality - 1..100.
    Output: float64 8x8 quality-scaled JPEG chrominance matrix (chroma is never adapted).
    """
    return quality_scaled_matrix(JPEG_CHROMINANCE_QMATRIX, quality)


def quantize(coeffs: np.ndarray, qmats: np.ndarray) -> np.ndarray:
    """
    Input:  coeffs - float (nby, nbx, 8, 8) DCT coefficients.
            qmats  - (nby, nbx, 8, 8) or (8, 8) (broadcast).
    Output: int32 (nby, nbx, 8, 8) = round(coeffs / qmats).
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    qmats = np.asarray(qmats, dtype=np.float64)
    if np.any(qmats <= 0) or not np.all(np.isfinite(qmats)):
        raise ValueError("quantization matrices must be finite and positive")
    q = np.broadcast_to(qmats, coeffs.shape)
    return np.round(coeffs / q).astype(np.int32)


def dequantize(qcoeffs: np.ndarray, qmats: np.ndarray) -> np.ndarray:
    """
    Input:  qcoeffs - int (nby, nbx, 8, 8); qmats - same shape or (8, 8).
    Output: float64 (nby, nbx, 8, 8) = qcoeffs * qmats.
    """
    qcoeffs = np.asarray(qcoeffs)
    return qcoeffs.astype(np.float64) * np.broadcast_to(qmats, qcoeffs.shape)
