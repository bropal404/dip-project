# OWNER: Gopal
"""Optional post-processing: 8x8 deblocking and Texture-only bilateral filtering."""

from __future__ import annotations

import numpy as np

from lib.config import CodecConfig


def deblock(image: np.ndarray, cfg: CodecConfig) -> np.ndarray:
    """
    Input:  image - float (H, W) or (H, W, 3), reconstructed (before clipping).
            cfg   - deblocking thresholds (alpha/beta-like, H.264-style).
    Output: float64 same shape; pixels next to 8x8 boundaries smoothed only where the
            step across the boundary is small (quantization artifact), not at real edges.
    """
    raise NotImplementedError


def bilateral_texture(image: np.ndarray, class_map: np.ndarray, cfg: CodecConfig) -> np.ndarray:
    """
    Input:  image     - float (H, W) or (H, W, 3).
            class_map - uint8 (nby, nbx) luma classes.
            cfg       - bilateral sigma_spatial, sigma_range, window size.
    Output: float64 same shape; bilateral filter applied ONLY inside Texture blocks,
            Flat and EdgeText blocks are left unchanged.
    """
    raise NotImplementedError
