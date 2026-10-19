# OWNER: Gopal
"""Quantization matrices (fixed / activity-only / class-aware), quantize and dequantize.

The encoder and decoder both build matrices ONLY through build_qmatrices(), from the
header + (class_map, scale_idx), so they cannot drift apart.
"""

from __future__ import annotations

import numpy as np

from lib.format import GuHeader


def quality_scaled_matrix(base: np.ndarray, quality: int) -> np.ndarray:
    """
    Input:  base - 8x8 JPEG base matrix (luma or chroma); quality - 1..100.
    Output: float64 8x8 matrix scaled by the IJG quality formula, entries clipped to >= 1.
    """
    raise NotImplementedError


def low_mid_mask(edge_cutoff: int) -> np.ndarray:
    """
    Input:  edge_cutoff - zig-zag index 0..64; positions < edge_cutoff are low/mid frequency.
    Output: bool 8x8 mask in natural (row, col) layout, True on low/mid frequencies.
            (Must use ZIG_ZAG_ORDER, not raster order - see TODO.md about _LOW_MID_MASK.)
    """
    raise NotImplementedError


def block_qmatrix(
    qbase: np.ndarray, block_class: int, scale: float, header: GuHeader
) -> np.ndarray:
    """
    Input:  qbase       - quality-scaled 8x8 luma matrix.
            block_class - 0 Flat, 1 EdgeText, 2 Texture.
            scale       - per-block scale from the side info.
            header      - gives quant_mode and edge_cutoff.
    Output: float64 8x8 matrix, entries >= 1:
              FIXED          -> qbase
              ACTIVITY_ONLY  -> qbase * scale (all frequencies, class ignored)
              ADAPTIVE       -> Flat/Texture: qbase * scale;
                                EdgeText: qbase * scale on low/mid, qbase on high freqs.
    """
    raise NotImplementedError


def build_qmatrices(
    header: GuHeader, class_map: np.ndarray | None, scale_idx: np.ndarray | None
) -> np.ndarray:
    """
    Input:  header    - GuHeader.
            class_map - uint8 (nby, nbx) or None when quant_mode == FIXED.
            scale_idx - uint8 (nby, nbx) or None when quant_mode == FIXED.
    Output: float64 (nby, nbx, 8, 8) per-block luma quantization matrices.
    """
    raise NotImplementedError


def chroma_qmatrix(quality: int) -> np.ndarray:
    """
    Input:  quality - 1..100.
    Output: float64 8x8 quality-scaled JPEG chrominance matrix (chroma is never adapted).
    """
    raise NotImplementedError


def quantize(coeffs: np.ndarray, qmats: np.ndarray) -> np.ndarray:
    """
    Input:  coeffs - float (nby, nbx, 8, 8) DCT coefficients.
            qmats  - (nby, nbx, 8, 8) or (8, 8) (broadcast).
    Output: int32 (nby, nbx, 8, 8) = round(coeffs / qmats).
    """
    raise NotImplementedError


def dequantize(qcoeffs: np.ndarray, qmats: np.ndarray) -> np.ndarray:
    """
    Input:  qcoeffs - int (nby, nbx, 8, 8); qmats - same shape or (8, 8).
    Output: float64 (nby, nbx, 8, 8) = qcoeffs * qmats.
    """
    raise NotImplementedError
