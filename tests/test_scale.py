# OWNER: Ujjwal
"""Tests for encoder.scale."""

import numpy as np
import pytest

from encoder.scale import (
    activity_scale,
    apply_class_constraints,
    reference_activity,
    scale_to_index,
)
from lib.config import BlockClass, CodecConfig, QuantMode
from lib.sideinfo import scale_table


def test_zero_activity_finite():
    """constant image -> finite, positive scales"""
    activity = np.zeros((3, 3))
    a_avg = reference_activity(activity)
    assert a_avg > 0
    for formula in ("inverse", "literal"):
        scale = activity_scale(activity, a_avg, formula)
        assert np.isfinite(scale).all() and (scale > 0).all()


def test_formulas():
    """inverse: 0.5 at A=0, 1 at A=A_avg; literal is its reciprocal"""
    activity = np.array([0.0, 10.0, 30.0])
    inv = activity_scale(activity, 10.0, "inverse")
    lit = activity_scale(activity, 10.0, "literal")
    assert np.allclose(inv, [0.5, 1.0, 2.0])
    assert np.allclose(lit, 1.0 / inv)
    with pytest.raises(ValueError):
        activity_scale(activity, 10.0, "bogus")
    with pytest.raises(ValueError):
        activity_scale(activity, 0.0)


def test_flat_cap():
    """Flat blocks never exceed flat_scale_cap"""
    cfg = CodecConfig()
    scale = np.array([[3.0, 3.0, 3.0]])
    classes = np.array([[BlockClass.FLAT, BlockClass.EDGE_TEXT, BlockClass.TEXTURE]])
    out = apply_class_constraints(scale, classes, cfg)
    assert out.tolist() == [[cfg.flat_scale_cap, 3.0, 3.0]]


def test_activity_only_skips_flat_cap_but_clips():
    """ACTIVITY_ONLY has no class conditioning; scales still clip to the table range"""
    cfg = CodecConfig(quant_mode=QuantMode.ACTIVITY_ONLY)
    out = apply_class_constraints(
        np.array([[3.0, 100.0, 0.01]]), np.zeros((1, 3), dtype=np.uint8), cfg
    )
    assert out.tolist() == [[3.0, cfg.scale_max, cfg.scale_min]]


def test_scale_to_index_nearest():
    """table entries map to their own index"""
    table = scale_table(16, 0.5, 4.0)
    idx = scale_to_index(table.reshape(4, 4), table)
    assert idx.dtype == np.uint8
    assert idx.ravel().tolist() == list(range(16))
    # slightly perturbed values still map to the same entry; extremes saturate
    assert scale_to_index(table * 1.01, table).tolist() == list(range(16))
    assert scale_to_index(np.array([0.01, 99.0]), table).tolist() == [0, 15]
