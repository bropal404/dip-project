# OWNER: Gopal
"""End-to-end encode -> .gu -> decode tests.

The fake_ujjwal tests use tests/fakes.py as the encoder, so they check Gopal's full
decode path now. The *_real_encoder tests use encoder.pipeline and skip until Ujjwal's
encoder is implemented.
"""

import numpy as np
import pytest

from decoder.pipeline import decode_file, decode_gu
from evaluation.metrics import psnr
from lib.config import BlockClass, CodecConfig, QuantMode


def test_roundtrip_dimensions_odd_size(fake_ujjwal):
    img = fake_ujjwal.sample_image(37, 53)
    cfg = CodecConfig(quant_mode=QuantMode.FIXED, quality=75)
    rgb, info = decode_gu(fake_ujjwal.reference_encode(img, cfg), cfg)
    assert rgb.shape == (37, 53, 3) and rgb.dtype == np.uint8
    assert info["class_map"] is None


@pytest.mark.parametrize("mode", list(QuantMode))
def test_roundtrip_all_modes(fake_ujjwal, mode):
    img = fake_ujjwal.sample_image()
    cfg = CodecConfig.for_experiment(mode, 75)
    rgb, info = decode_gu(fake_ujjwal.reference_encode(img, cfg), cfg)
    assert psnr(img, rgb) > 28.0
    assert info["deblocking"] == mode.post_filters
    assert info["bilateral"] == mode.post_filters


def test_quality_increases_psnr_and_size(fake_ujjwal):
    img = fake_ujjwal.sample_image()
    results = []
    for q in (20, 50, 90):
        cfg = CodecConfig(quant_mode=QuantMode.FIXED, quality=q)
        data = fake_ujjwal.reference_encode(img, cfg)
        results.append((len(data), psnr(img, decode_gu(data, cfg)[0])))
    sizes, psnrs = zip(*results, strict=True)
    assert list(sizes) == sorted(sizes) and list(psnrs) == sorted(psnrs)


def test_scale_changes_rate(fake_ujjwal):
    img = fake_ujjwal.sample_image(64, 64)
    cfg = CodecConfig(quant_mode=QuantMode.ACTIVITY_ONLY, quality=75)
    grid = (8, 8)
    tex = np.full(grid, BlockClass.TEXTURE, np.uint8)
    fine = fake_ujjwal.reference_encode(img, cfg, tex, np.zeros(grid, np.uint8))
    coarse = fake_ujjwal.reference_encode(img, cfg, tex, np.full(grid, 15, np.uint8))
    assert len(coarse) < len(fine)
    assert psnr(img, decode_gu(coarse, cfg)[0]) < psnr(img, decode_gu(fine, cfg)[0])


def test_constant_image(fake_ujjwal):
    img = np.full((24, 40, 3), (90, 140, 200), np.uint8)
    cfg = CodecConfig(quant_mode=QuantMode.FIXED, quality=90)
    rgb, _ = decode_gu(fake_ujjwal.reference_encode(img, cfg), cfg)
    assert np.abs(rgb.astype(int) - img).max() <= 2


def test_grayscale_stream(fake_ujjwal):
    img = fake_ujjwal.sample_image()[..., 0]
    cfg = CodecConfig(quant_mode=QuantMode.FIXED, quality=80)
    rgb, info = decode_gu(fake_ujjwal.reference_encode(img, cfg), cfg)
    assert info["header"].color_mode == 0
    assert psnr(img, rgb[..., 0]) > 30.0
    np.testing.assert_array_equal(rgb[..., 0], rgb[..., 2])


def test_bilateral_skipped_without_classes(fake_ujjwal):
    img = fake_ujjwal.sample_image()
    for mode in (QuantMode.FIXED, QuantMode.ACTIVITY_ONLY):
        enc = CodecConfig(quant_mode=mode, quality=75)
        _, info = decode_gu(
            fake_ujjwal.reference_encode(img, enc), CodecConfig(bilateral_texture=True)
        )
        assert info["bilateral"] is False


def test_decode_file(fake_ujjwal, tmp_path):
    img = fake_ujjwal.sample_image()
    cfg = CodecConfig(quant_mode=QuantMode.FIXED, quality=60)
    path = tmp_path / "x.gu"
    path.write_bytes(fake_ujjwal.reference_encode(img, cfg))
    rgb, _ = decode_file(path, cfg)
    assert rgb.shape == img.shape


# --- real encoder (Ujjwal) -------------------------------------------------------


def _real_encode(img, cfg):
    from encoder.pipeline import encode_image

    try:
        return encode_image(img, cfg)
    except NotImplementedError:
        pytest.skip("encoder.pipeline not implemented yet (Ujjwal)")


@pytest.mark.parametrize("mode", list(QuantMode))
def test_roundtrip_real_encoder(mode):
    from tests.fakes import sample_image

    img = sample_image(37, 53)
    cfg = CodecConfig.for_experiment(mode, 75)
    data, info = _real_encode(img, cfg)
    rgb, _ = decode_gu(data, cfg)
    assert rgb.shape == img.shape
    assert psnr(img, rgb) > 28.0
    assert info["total_bytes"] == len(data)


def test_deterministic_real_encoder():
    from tests.fakes import sample_image

    img = sample_image()
    cfg = CodecConfig()
    assert _real_encode(img, cfg)[0] == _real_encode(img, cfg)[0]
