# OWNER: Gopal
"""Tests for decoder.reconstruction."""

import numpy as np
import pytest

from decoder.bitstream import GuFormatError, parse_gu
from decoder.reconstruction import reconstruct_image, reconstruct_plane, upsample_chroma
from encoder.transform import dct2_blocks
from lib.config import JPEG_LUMINANCE_QMATRIX, CodecConfig, QuantMode


@pytest.mark.parametrize("method", ["nearest", "bilinear", "bicubic"])
def test_upsample_shape_and_constant(method):
    out = upsample_chroma(np.full((4, 5), 77.0), 7, 9, method)
    assert out.shape == (7, 9)
    np.testing.assert_allclose(out, 77.0, atol=1e-9)


@pytest.mark.parametrize("method", ["nearest", "bilinear", "bicubic"])
def test_upsample_cosited_samples_preserved(method):
    src = np.random.default_rng(0).uniform(0, 255, (4, 5))
    out = upsample_chroma(src, 8, 10, method)
    np.testing.assert_allclose(out[::2, ::2], src, atol=1e-6)


def test_bilinear_midpoints():
    src = np.array([[0.0, 10.0], [20.0, 30.0]])
    out = upsample_chroma(src, 4, 4, "bilinear")
    assert out[0, 1] == pytest.approx(5.0)
    assert out[1, 1] == pytest.approx(15.0)


def test_upsample_rejects_bad_shape():
    with pytest.raises(ValueError):
        upsample_chroma(np.zeros((3, 5)), 7, 9)
    with pytest.raises(ValueError):
        upsample_chroma(np.zeros((4, 5)), 7, 9, "lanczos")


def test_reconstruct_plane_constant(fake_ujjwal):
    # DC-only block of value 100 -> constant 100 after +128 level shift.
    q = np.zeros((2, 2, 8, 8), np.int32)
    q[..., 0, 0] = round(dct2_blocks(np.full((8, 8), 100.0 - 128.0))[0, 0] / 16)
    plane = reconstruct_plane(q, JPEG_LUMINANCE_QMATRIX, 13, 11)
    assert plane.shape == (13, 11)
    np.testing.assert_allclose(plane, 100.0, atol=0.5)


def test_reconstruct_plane_grid_mismatch(fake_ujjwal):
    with pytest.raises(ValueError):
        reconstruct_plane(np.zeros((1, 1, 8, 8), np.int32), JPEG_LUMINANCE_QMATRIX, 9, 8)


@pytest.mark.parametrize("subsample", [True, False])
def test_reconstruct_image_shape(fake_ujjwal, subsample):
    img = fake_ujjwal.sample_image(21, 30)
    cfg = CodecConfig(
        quant_mode=QuantMode.ADAPTIVE_NO_FILTERS, quality=90, chroma_subsample=subsample
    )
    rgb, class_map = reconstruct_image(parse_gu(fake_ujjwal.reference_encode(img, cfg)), cfg)
    assert rgb.shape == (21, 30, 3)
    assert class_map.shape == (3, 4)


def test_reconstruct_image_bad_payload(fake_ujjwal):
    img = fake_ujjwal.sample_image(16, 16)
    cfg = CodecConfig(quant_mode=QuantMode.FIXED, quality=50)
    parsed = parse_gu(fake_ujjwal.reference_encode(img, cfg))
    broken = type(parsed)(parsed.header, parsed.side_info, [b"\x00", *parsed.plane_payloads[1:]])
    with pytest.raises(GuFormatError):
        reconstruct_image(broken, cfg)
