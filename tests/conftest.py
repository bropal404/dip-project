# OWNER: Gopal
"""Shared fixtures."""

import pytest

from tests import fakes


@pytest.fixture
def fake_ujjwal(monkeypatch):
    """Replace Ujjwal's stub functions used by Gopal's code with tests/fakes.py doubles."""
    import decoder.reconstruction as rec
    import encoder.quantization as quant

    monkeypatch.setattr(quant, "scale_table", fakes.scale_table)
    monkeypatch.setattr(rec, "merge_blocks", fakes.merge_blocks)
    monkeypatch.setattr(rec, "crop", fakes.crop)
    monkeypatch.setattr(rec, "ycbcr_to_rgb", fakes.ycbcr_to_rgb)
    monkeypatch.setattr(rec, "unpack_side_info", fakes.unpack_side_info)
    return fakes
