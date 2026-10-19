# OWNER: Ujjwal
"""Per-block gradient activity and edge density on the original luma plane."""

from __future__ import annotations

import numpy as np

from lib.config import CodecConfig


def gradient_magnitude(y: np.ndarray) -> np.ndarray:
    """
    Input:  y - float array (H', W'), padded luma plane (0..255).
    Output: float64 array (H', W'), Sobel gradient magnitude sqrt(Gx^2 + Gy^2).
    """
    raise NotImplementedError


def edge_map(y: np.ndarray, cfg: CodecConfig) -> np.ndarray:
    """
    Input:  y - float array (H', W'), padded luma plane.
            cfg - thresholds for the edge detector (Canny sigma / thresholds, or Otsu).
    Output: bool array (H', W'), True at edge pixels.
    """
    raise NotImplementedError


def block_activity(grad: np.ndarray, block: int = 8) -> np.ndarray:
    """
    Input:  grad - gradient magnitude (H', W').
    Output: float64 array (nby, nbx), A(B) = mean gradient magnitude in each block.
    """
    raise NotImplementedError


def block_edge_density(edges: np.ndarray, block: int = 8) -> np.ndarray:
    """
    Input:  edges - bool edge map (H', W').
    Output: float64 array (nby, nbx), fraction of edge pixels per block, in [0, 1].
    """
    raise NotImplementedError


def compute_block_features(y: np.ndarray, cfg: CodecConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Input:  y - padded luma plane (H', W'); cfg - codec config.
    Output: (activity (nby, nbx), edge_density (nby, nbx)).
    """
    raise NotImplementedError
