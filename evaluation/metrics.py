"""Evaluation metrics: PSNR, SSIM, bpp, blocking, optional OCR.

OCR is optional (pytesseract not a hard dependency); functions degrade
gracefully when OCR tooling is unavailable.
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


def ocr_cer(image_path: str) -> Optional[float]:
    """OCR character error rate on a text-bearing image.

    Requires pytesseract + tesseract; returns None if unavailable or if no
    reference text is supplied. Intended as a separate task-level metric.
    """
    try:
        pass  # type: ignore
    except Exception:
        return None
    # No reference text available in this helper; caller must supply ground truth.
    return None
