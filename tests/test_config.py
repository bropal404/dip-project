# OWNER: Gopal
"""Tests for lib.config (the frozen shared contract)."""

import pytest

from lib.config import BlockClass, CodecConfig, QuantMode
from lib.format import GuQuantMode


def test_defaults_validate():
    CodecConfig().validate()


def test_mode_mapping():
    assert QuantMode.FIXED.file_mode is GuQuantMode.FIXED
    assert QuantMode.ACTIVITY_ONLY.file_mode is GuQuantMode.ACTIVITY_ONLY
    assert QuantMode.ADAPTIVE_NO_FILTERS.file_mode is GuQuantMode.ADAPTIVE
    assert QuantMode.FULL_PIPELINE.file_mode is GuQuantMode.ADAPTIVE
    assert [m.post_filters for m in QuantMode] == [False, False, False, True]


def test_for_experiment_sets_filters():
    full = CodecConfig.for_experiment(QuantMode.FULL_PIPELINE, 75)
    assert full.deblocking and full.bilateral_texture
    plain = CodecConfig.for_experiment(QuantMode.ADAPTIVE_NO_FILTERS, 75)
    assert not plain.deblocking and not plain.bilateral_texture


def test_class_codes_fit_two_bits():
    assert [c.value for c in BlockClass] == [0, 1, 2]


@pytest.mark.parametrize(
    "field, value",
    [
        ("quality", 0),
        ("quality", 101),
        ("edge_cutoff", 65),
        ("scale_min", 0.0),
        ("scale_formula", "x"),
        ("bilateral_window", 4),
        ("n_scales", 1),
    ],
)
def test_validate_rejects(field, value):
    cfg = CodecConfig()
    setattr(cfg, field, value)
    with pytest.raises(ValueError):
        cfg.validate()
