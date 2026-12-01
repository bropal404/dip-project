# OWNER: Gopal
"""Visual comparison of an original and a processed image.

The per-pixel difference is the Manhattan (L1) distance between the two RGB triples,
|dR| + |dG| + |dB|, in 0..765. The original is converted to grayscale (BT.601 luma) and
the difference is painted over it in red: the larger the change, the stronger the red.
"""

from __future__ import annotations

import numpy as np

MAX_DIFF = 3 * 255
_LUMA = np.array([0.299, 0.587, 0.114])


def _check_pair(original: np.ndarray, processed: np.ndarray) -> None:
    for name, img in (("original", original), ("processed", processed)):
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"{name} must have shape (H, W, 3), got {img.shape}")
    if original.shape != processed.shape:
        raise ValueError(
            f"image sizes differ: original {original.shape[:2]} vs processed {processed.shape[:2]}"
        )


def manhattan_diff(original: np.ndarray, processed: np.ndarray) -> np.ndarray:
    """
    Input:  original, processed - uint8 (H, W, 3), same shape.
    Output: int32 (H, W) = |dR| + |dG| + |dB| per pixel, in 0..765.
            Raise ValueError if the shapes differ.
    """
    original, processed = np.asarray(original), np.asarray(processed)
    _check_pair(original, processed)
    return np.abs(original.astype(np.int32) - processed.astype(np.int32)).sum(axis=2)


def to_gray(rgb: np.ndarray) -> np.ndarray:
    """
    Input:  rgb - uint8 (H, W, 3).
    Output: uint8 (H, W) BT.601 luma, 0.299 R + 0.587 G + 0.114 B, rounded.
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"rgb must have shape (H, W, 3), got {rgb.shape}")
    return np.clip(np.round(rgb.astype(np.float64) @ _LUMA), 0, 255).astype(np.uint8)


def highlight_diff(
    original: np.ndarray, processed: np.ndarray, max_diff: float | None = None
) -> tuple[np.ndarray, dict]:
    """
    Input:  original, processed - uint8 (H, W, 3), same shape.
            max_diff - difference that maps to full red (1..765). None -> the largest
            difference found in this pair, so the strongest change is fully red. Pass a
            fixed value (e.g. 765) to compare several pairs on one scale.
    Output: (image, stats). image is uint8 (H, W, 3): the grayscale original blended
            toward pure red by alpha = min(diff / max_diff, 1) per pixel, so unchanged
            pixels stay gray. stats has "max_diff_used", "max_diff", "mean_diff",
            "changed_fraction" (pixels with diff > 0) and "psnr" (dB, inf if identical).
    """
    diff = manhattan_diff(original, processed)
    peak = int(diff.max())
    if max_diff is None:
        max_diff = float(max(peak, 1))
    if not (0 < max_diff <= MAX_DIFF):
        raise ValueError(f"max_diff must be in (0, {MAX_DIFF}], got {max_diff}")

    alpha = np.minimum(diff / max_diff, 1.0)[..., None]
    gray = to_gray(original).astype(np.float64)[..., None]
    red = np.array([255.0, 0.0, 0.0])
    out = (1.0 - alpha) * gray + alpha * red
    mse = float(np.mean((np.asarray(original, float) - np.asarray(processed, float)) ** 2))
    stats = {
        "max_diff_used": float(max_diff),
        "max_diff": peak,
        "mean_diff": float(diff.mean()),
        "changed_fraction": float((diff > 0).mean()),
        "psnr": float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse)),
    }
    return np.clip(np.round(out), 0, 255).astype(np.uint8), stats
