# OWNER: Gopal
"""Evaluation metrics: PSNR, SSIM, bpp, side-info fraction, blocking.

OCR lives in evaluation/ocr.py (Ujjwal).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

try:
    from skimage.metrics import structural_similarity

    _HAS_SKIMAGE = True
except Exception:  # pragma: no cover - optional dependency
    structural_similarity = None
    _HAS_SKIMAGE = False


def psnr(original: np.ndarray, reconstructed: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio in dB."""
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    if original.shape != reconstructed.shape:
        raise ValueError(f"shape mismatch: {original.shape} vs {reconstructed.shape}")
    mse = float(np.mean((original - reconstructed) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val**2) / mse))


def ssim(original: np.ndarray, reconstructed: np.ndarray) -> Optional[float]:
    """Structural Similarity Index. Returns None if scikit-image unavailable."""
    if not _HAS_SKIMAGE:
        return None
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    if original.shape != reconstructed.shape:
        raise ValueError(f"shape mismatch: {original.shape} vs {reconstructed.shape}")
    if original.ndim == 3:
        return float(
            structural_similarity(original, reconstructed, channel_axis=2, data_range=255.0)
        )
    return float(structural_similarity(original, reconstructed, data_range=255.0))


def bpp(total_bytes: int, height: int, width: int) -> float:
    """Bits per pixel from total bitstream size (header + side info + payload)."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    return (total_bytes * 8.0) / (height * width)


def blocking_metric(image: np.ndarray, block_size: int = 8) -> float:
    """Mean absolute discontinuity across 8x8 block boundaries (lower is better)."""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape[:2]
    discs = []
    # horizontal boundaries
    for b in range(block_size, h, block_size):
        if b < h:
            discs.append(np.mean(np.abs(image[b - 1, :] - image[b, :])))
    # vertical boundaries
    for b in range(block_size, w, block_size):
        if b < w:
            discs.append(np.mean(np.abs(image[:, b - 1] - image[:, b])))
    if not discs:
        return 0.0
    return float(np.mean(discs))


def side_info_fraction(side_info_bytes: int, total_bytes: int) -> float:
    """
    Input:  side_info_bytes - bytes of the SIDE INFO section (incl. its length field);
            total_bytes - full .gu file size.
    Output: side_info_bytes / total_bytes in [0, 1]. Raise ValueError if total_bytes <= 0.
    """
    if total_bytes <= 0:
        raise ValueError("total_bytes must be positive")
    if not (0 <= side_info_bytes <= total_bytes):
        raise ValueError(f"side_info_bytes {side_info_bytes} not in [0, {total_bytes}]")
    return side_info_bytes / total_bytes
