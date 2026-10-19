# OWNER: Ujjwal
"""Tests for encoder.io."""

import numpy as np
import pytest
from PIL import Image

from encoder.io import load_image, to_bmp


def test_load_png_rgba_composites_alpha(tmp_path):
    """RGBA PNG -> (H, W, 3) uint8, transparent pixels become white"""
    rgba = np.zeros((4, 4, 4), dtype=np.uint8)
    rgba[..., :3] = (10, 20, 30)
    rgba[:2, :, 3] = 255  # top half opaque, bottom half fully transparent
    Image.fromarray(rgba, "RGBA").save(tmp_path / "a.png")
    out = load_image(tmp_path / "a.png")
    assert out.shape == (4, 4, 3) and out.dtype == np.uint8
    assert (out[:2] == (10, 20, 30)).all()
    assert (out[2:] == 255).all()


def test_load_grayscale_replicates_channels(tmp_path):
    """L-mode image -> 3 identical channels"""
    gray = np.arange(30, dtype=np.uint8).reshape(5, 6)
    Image.fromarray(gray, "L").save(tmp_path / "g.png")
    out = load_image(tmp_path / "g.png")
    assert out.shape == (5, 6, 3)
    for c in range(3):
        assert (out[..., c] == gray).all()


def test_load_16bit_scaled_to_8bit(tmp_path):
    """16-bit grayscale -> 8-bit (65535 -> 255, 0 -> 0)"""
    arr = np.array([[0, 65535], [32896, 257]], dtype=np.uint16)
    Image.fromarray(arr).save(tmp_path / "w.png")
    out = load_image(tmp_path / "w.png")
    assert out[0, 0, 0] == 0 and out[0, 1, 0] == 255
    assert out[1, 0, 0] == 128 and out[1, 1, 0] == 1


def test_load_palette_with_transparency(tmp_path):
    """palette PNG with a transparent index -> white background"""
    img = Image.new("P", (2, 1))
    img.putpalette([255, 0, 0, 0, 255, 0] + [0] * 250 * 3)
    img.putdata([0, 1])
    img.save(tmp_path / "p.png", transparency=1)
    out = load_image(tmp_path / "p.png")
    assert tuple(out[0, 0]) == (255, 0, 0)
    assert tuple(out[0, 1]) == (255, 255, 255)


def test_unreadable_raises_value_error(tmp_path):
    """non-image file -> ValueError; missing file -> FileNotFoundError"""
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        load_image(bad)
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_to_bmp_roundtrip(tmp_path):
    """to_bmp then load_image returns identical pixels"""
    rgb = np.random.default_rng(0).integers(0, 256, (7, 11, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(tmp_path / "src.png")
    dst = to_bmp(tmp_path / "src.png", tmp_path / "out" / "dst.bmp")
    assert dst.exists()
    assert dst.read_bytes()[:2] == b"BM"
    assert (load_image(dst) == rgb).all()
