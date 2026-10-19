# OWNER: Ujjwal
"""Tests for encoder.activity."""

import numpy as np

from encoder.activity import (
    block_activity,
    block_edge_density,
    compute_block_features,
    edge_map,
    gradient_magnitude,
)
from lib.config import CodecConfig


def _step(size=32):
    img = np.zeros((size, size))
    img[:, size // 2 :] = 255.0
    return img


def test_flat_block_zero_activity():
    """constant image -> activity 0, edge density 0"""
    for detector in ("canny", "sobel_otsu"):
        cfg = CodecConfig(edge_detector=detector)
        activity, density = compute_block_features(np.full((16, 24), 90.0), cfg)
        assert activity.shape == density.shape == (2, 3)
        assert (activity == 0).all() and (density == 0).all()


def test_gradient_of_ramp():
    """unit horizontal ramp -> Sobel magnitude 8 in the interior"""
    ramp = np.tile(np.arange(16, dtype=np.float64), (16, 1))
    grad = gradient_magnitude(ramp)
    assert np.allclose(grad[2:-2, 2:-2], 8.0)


def test_step_edge_high_density():
    """vertical step edge -> high activity, nonzero edge density"""
    for detector in ("canny", "sobel_otsu"):
        activity, density = compute_block_features(_step(), CodecConfig(edge_detector=detector))
        assert activity[:, 1:3].max() > 100  # blocks touching the step at x = 16
        assert density[:, 1:3].max() > 0
        assert (activity[:, 0] == 0).all() and (density[:, 0] == 0).all()
        assert ((density >= 0) & (density <= 1)).all()


def test_noise_texture_activity():
    """random noise -> high activity everywhere, densities stay in [0, 1]"""
    noise = np.random.default_rng(5).uniform(0, 255, (64, 64))
    activity, density = compute_block_features(noise, CodecConfig())
    assert activity.min() > 50
    assert ((density >= 0) & (density <= 1)).all()


def test_block_reductions():
    """block means over a hand-made map"""
    grad = np.zeros((16, 16))
    grad[:8, :8] = 4.0
    edges = np.zeros((16, 16), dtype=bool)
    edges[8:, 8:][:4] = True  # half of the bottom-right block
    assert np.allclose(block_activity(grad), [[4, 0], [0, 0]])
    assert np.allclose(block_edge_density(edges), [[0, 0], [0, 0.5]])


def test_edge_map_shape_and_dtype():
    """edge maps are bool arrays shaped like the input"""
    for detector in ("canny", "sobel_otsu"):
        out = edge_map(_step(), CodecConfig(edge_detector=detector))
        assert out.dtype == bool and out.shape == (32, 32)
