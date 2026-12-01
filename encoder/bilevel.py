# OWNER: Gopal
"""Bi-level mode for EdgeText blocks: fit and rate-distortion decision (encoder only).

Why: a sharp text stroke is a step edge. Its DCT spreads energy over all 64 coefficients,
so a DCT codec either spends many bits on it or rings (Gibbs phenomenon) around it.
Two grey levels and a binary mask describe a step edge almost exactly and, with context
coding (lib/bilevel.py), cheaply.

1. Fit (fit_bilevel): the best two-level description of a block is a 2-level Lloyd-Max
   quantizer of its pixel values (Lloyd 1957 / Max 1960; = 2-means clustering):
       repeat: threshold t = (lo + hi) / 2               (nearest-level rule)
               lo, hi = mean of pixels below / above t   (centroid rule)
   Each step can only lower the squared error, and 4 iterations are plenty for 64 pixels.
   This is also Block Truncation Coding (Delp & Mitchell 1979) with MSE-optimal levels.

2. Decision (choose_bilevel): classic Lagrangian rate-distortion choice per block
       use bi-level  if  D_bl + lambda * R_bl  <  D_dct + lambda * R_dct
   D = squared error of the block, R = bits. lambda converts bits into squared error.
   High-rate theory for a uniform quantizer with step Q gives D = Q^2 / 12 and
   dD/dR = -2 ln2 * D, so lambda = mult * (ln 2 / 6) * Q^2. Q is the median entry of the
   image's luma quantization matrix, and mult is calibrated on the calibration images.

3. Gate: only EdgeText blocks (the classifier's high-activity, high-edge-density class)
   may switch. This is where the classical analysis is used: Flat blocks are already
   cheap for the DCT and Texture blocks are not two-level, so testing them is wasted work
   (cfg.bilevel_classes = "all" turns the gate off for the ablation).
"""

from __future__ import annotations

import math

import numpy as np

from lib.bilevel import estimate_bits
from lib.config import BlockClass, CodecConfig

LLOYD_ITERATIONS = 4
# Bits a bi-level block still costs outside the mask/levels: its DC difference and the
# end-of-block code in the luma DCT payload (the DC is kept so DC prediction keeps working).
DCT_STUB_BITS = 6


def fit_bilevel(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Input:  blocks - float (nby, nbx, 8, 8) luma pixels (0..255).
    Output: (mask uint8 (nby, nbx, 8, 8), lo, hi int64 (nby, nbx), sse float (nby, nbx))
            with pixel ~ hi where mask == 1 else lo; sse is the squared error of that.
    """
    blocks = np.asarray(blocks, dtype=np.float64)
    lo = blocks.min(axis=(2, 3))
    hi = blocks.max(axis=(2, 3))
    for _ in range(LLOYD_ITERATIONS):
        mask = blocks > ((lo + hi) / 2)[..., None, None]
        n_hi = mask.sum(axis=(2, 3))
        n_lo = 64 - n_hi
        sum_hi = (blocks * mask).sum(axis=(2, 3))
        sum_lo = blocks.sum(axis=(2, 3)) - sum_hi
        hi = np.where(n_hi > 0, sum_hi / np.maximum(n_hi, 1), hi)
        lo = np.where(n_lo > 0, sum_lo / np.maximum(n_lo, 1), lo)
    lo = np.clip(np.round(lo), 0, 255).astype(np.int64)
    hi = np.clip(np.round(hi), 0, 255).astype(np.int64)
    recon = np.where(mask, hi[..., None, None], lo[..., None, None])
    sse = ((blocks - recon) ** 2).sum(axis=(2, 3))
    return mask.astype(np.uint8), lo, hi, sse


def lagrange_lambda(qmatrix: np.ndarray, mult: float) -> float:
    """lambda = mult * (ln 2 / 6) * median(Q)^2 (squared error per bit)."""
    return mult * math.log(2) / 6.0 * float(np.median(qmatrix)) ** 2


def choose_bilevel(
    blocks: np.ndarray,
    class_map: np.ndarray,
    sse_dct: np.ndarray,
    bits_dct: np.ndarray,
    qmatrix: np.ndarray,
    cfg: CodecConfig,
) -> dict:
    """
    Input:  blocks   - float (nby, nbx, 8, 8) original luma pixels (padded plane).
            class_map - uint8 (nby, nbx) Flat / EdgeText / Texture from the classifier.
            sse_dct  - float (nby, nbx) squared error of each block with normal DCT coding.
            bits_dct - (nby, nbx) Huffman bits of each block with normal DCT coding.
            qmatrix  - 8x8 quality-scaled luma matrix (sets lambda).
            cfg      - bilevel_lambda_mult, bilevel_classes.
    Output: {"modes", "masks", "lo", "hi"} ready for lib.bilevel.encode_bilevel;
            modes is uint8 (nby, nbx), 1 = use the bi-level mode.
    """
    mask, lo, hi, sse_bl = fit_bilevel(blocks)
    if cfg.bilevel_classes == "edge":
        candidates = class_map == BlockClass.EDGE_TEXT
    else:
        candidates = np.ones(class_map.shape, dtype=bool)
    # Rate estimate: code every candidate as bi-level once and measure each block's bits.
    bits_bl = estimate_bits(candidates, mask, lo, hi) + DCT_STUB_BITS
    lam = lagrange_lambda(qmatrix, cfg.bilevel_lambda_mult)
    better = sse_bl + lam * bits_bl < sse_dct + lam * np.asarray(bits_dct, dtype=np.float64)
    return {"modes": (candidates & better).astype(np.uint8), "masks": mask, "lo": lo, "hi": hi}
