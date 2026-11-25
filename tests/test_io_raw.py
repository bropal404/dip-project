# OWNER: Gopal
"""Camera RAW loading in encoder.io (rawpy is faked; no real RAW file needed)."""

import sys
import types

import numpy as np
import pytest

from encoder.io import load_image, to_bmp


def _fake_rawpy(monkeypatch, rgb):
    class Raw:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def postprocess(self, **kw):
            assert kw == {"use_camera_wb": True, "output_bps": 8}
            return rgb

    mod = types.ModuleType("rawpy")
    mod.imread = lambda path: Raw()
    monkeypatch.setitem(sys.modules, "rawpy", mod)


def test_raw_dispatch_and_bmp(monkeypatch, tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (6, 9, 3), dtype=np.uint8)
    _fake_rawpy(monkeypatch, rgb)
    src = tmp_path / "shot.DNG"
    src.write_bytes(b"x")
    np.testing.assert_array_equal(load_image(src), rgb)
    out = to_bmp(src, tmp_path / "o.bmp")
    np.testing.assert_array_equal(load_image(out), rgb)


def test_raw_without_rawpy_gives_helpful_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "rawpy", None)  # makes `import rawpy` fail
    src = tmp_path / "a.nef"
    src.write_bytes(b"x")
    with pytest.raises(ValueError, match="uv sync --extra raw"):
        load_image(src)


def test_corrupt_raw_is_value_error(tmp_path):
    pytest.importorskip("rawpy")
    src = tmp_path / "bad.dng"
    src.write_bytes(b"not a raw file")
    with pytest.raises(ValueError, match="cannot read RAW"):
        load_image(src)
