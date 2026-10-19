# OWNER: Ujjwal
"""Tests for encoder.classify."""

import numpy as np
import pytest

from encoder.classify import classify_blocks
from lib.config import BlockClass, CodecConfig

CFG = CodecConfig(flat_activity_max=8.0, edge_text_edge_density_min=0.10)


def test_thresholds_map_to_classes():
    """hand-made (activity, density) grid -> expected class codes"""
    activity = np.array([[1.0, 50.0], [50.0, 2.0]])
    density = np.array([[0.9, 0.5], [0.01, 0.0]])
    out = classify_blocks(activity, density, CFG)
    assert out.dtype == np.uint8
    assert out.tolist() == [
        [BlockClass.FLAT, BlockClass.EDGE_TEXT],
        [BlockClass.TEXTURE, BlockClass.FLAT],
    ]


def test_boundary_values():
    """values exactly at thresholds follow the documented comparison rule"""
    # activity == flat max -> FLAT; density == min (activity above flat max) -> EDGE_TEXT
    activity = np.array([[8.0, 8.0 + 1e-9, 20.0]])
    density = np.array([[0.5, 0.10, 0.10 - 1e-9]])
    assert classify_blocks(activity, density, CFG).tolist() == [[0, 1, 2]]


def test_shape_mismatch_raises():
    """mismatched inputs raise ValueError"""
    with pytest.raises(ValueError):
        classify_blocks(np.zeros((2, 2)), np.zeros((2, 3)), CFG)
