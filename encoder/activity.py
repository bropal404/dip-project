# OWNER: Ujjwal
"""Per-block gradient activity and edge density on the original luma plane.

Definitions (all on the padded luma plane, intensities 0..255):
  * gradient magnitude: standard (unnormalized) 3x3 Sobel, sqrt(Gx^2 + Gy^2), border = nearest.
    A ramp of slope 1 grey level per pixel gives a magnitude of 8.
  * activity A(B): mean gradient magnitude over the 64 pixels of block B.
  * edge map: Canny (default) or Sobel magnitude thresholded with Otsu.
  * edge density: fraction of the 64 pixels of block B that are edge pixels.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import feature, filters

from encoder.blocks import split_blocks
from lib.config import CodecConfig

# The "sobel_otsu" detector never marks pixels whose gradient is below this, so that a
# near-constant image (Otsu would split pure noise) has no edges.
_MIN_EDGE_GRADIENT = 8.0


def _check_plane(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2 or y.size == 0:
        raise ValueError(f"expected a non-empty 2-D plane, got shape {y.shape}")
    return y


def gradient_magnitude(y: np.ndarray) -> np.ndarray:
    """
    Input:  y - float array (H', W'), padded luma plane (0..255).
    Output: float64 array (H', W'), Sobel gradient magnitude sqrt(Gx^2 + Gy^2).
    """
    y = _check_plane(y)
    gx = ndimage.sobel(y, axis=1, mode="nearest")
    gy = ndimage.sobel(y, axis=0, mode="nearest")
    return np.hypot(gx, gy)


def edge_map(y: np.ndarray, cfg: CodecConfig) -> np.ndarray:
    """
    Input:  y - float array (H', W'), padded luma plane.
            cfg - thresholds for the edge detector (Canny sigma / thresholds, or Otsu).
    Output: bool array (H', W'), True at edge pixels.
            cfg.canny_low / canny_high are in grey levels per pixel (0..255 scale); None
            uses scikit-image's defaults (10% / 20% of the normalized 0..1 range).
    """
    y = _check_plane(y)
    if cfg.edge_detector == "canny":
        low = None if cfg.canny_low is None else cfg.canny_low / 255.0
        high = None if cfg.canny_high is None else cfg.canny_high / 255.0
        return feature.canny(
            y / 255.0, sigma=cfg.canny_sigma, low_threshold=low, high_threshold=high
        )
    if cfg.edge_detector == "sobel_otsu":
        grad = gradient_magnitude(y)
        if grad.max() < _MIN_EDGE_GRADIENT:
            return np.zeros(y.shape, dtype=bool)
        threshold = max(float(filters.threshold_otsu(grad)), _MIN_EDGE_GRADIENT)
        return grad > threshold
    raise ValueError(f"unknown edge_detector {cfg.edge_detector!r}")


def block_activity(grad: np.ndarray, block: int = 8) -> np.ndarray:
    """
    Input:  grad - gradient magnitude (H', W').
    Output: float64 array (nby, nbx), A(B) = mean gradient magnitude in each block.
    """
    return split_blocks(np.asarray(grad, dtype=np.float64), block).mean(axis=(2, 3))


def block_edge_density(edges: np.ndarray, block: int = 8) -> np.ndarray:
    """
    Input:  edges - bool edge map (H', W').
    Output: float64 array (nby, nbx), fraction of edge pixels per block, in [0, 1].
    """
    return split_blocks(np.asarray(edges, dtype=bool), block).mean(axis=(2, 3))


def compute_block_features(y: np.ndarray, cfg: CodecConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Input:  y - padded luma plane (H', W'); cfg - codec config.
    Output: (activity (nby, nbx), edge_density (nby, nbx)).
    """
    y = _check_plane(y)
    activity = block_activity(gradient_magnitude(y))
    density = block_edge_density(edge_map(y, cfg))
    return activity, density
