# OWNER: Gopal
"""Rate control (encoder.ratecontrol) and the CLI --target-bpp path."""

import numpy as np
import pytest

from encoder.pipeline import encode_image
from encoder.ratecontrol import encode_to_target
from lib.config import CodecConfig, QuantMode
from scripts import cli
from tests.fakes import sample_image

RGB = sample_image(64, 80)


def _bpp(n):
    return 8.0 * n / (64 * 80)


@pytest.mark.parametrize("mode", [QuantMode.FIXED, QuantMode.ADAPTIVE_NO_FILTERS])
@pytest.mark.parametrize("target", [1.0, 2.0, 4.0])
def test_hits_target_from_below(mode, target):
    cfg = CodecConfig.for_experiment(mode, 50)
    r = encode_to_target(RGB, cfg, target)
    assert r.bpp <= target and r.bpp == _bpp(len(r.data))
    if r.quality < 100:
        nxt, _ = encode_image(RGB, CodecConfig.for_experiment(mode, r.quality + 1))
        assert _bpp(len(nxt)) > target


def test_huge_target_gives_quality_100_and_tiny_target_raises():
    cfg = CodecConfig.for_experiment(QuantMode.FIXED, 50)
    assert encode_to_target(RGB, cfg, 1000.0).quality == 100
    with pytest.raises(ValueError, match="smallest achievable"):
        encode_to_target(RGB, cfg, 0.01)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            encode_to_target(RGB, cfg, bad)


def test_deterministic_and_cache_reused():
    cfg = CodecConfig.for_experiment(QuantMode.ADAPTIVE_NO_FILTERS, 50)
    cache: dict = {}
    a = encode_to_target(RGB, cfg, 2.0, cache)
    b = encode_to_target(RGB, cfg, 2.0, cache)
    assert a.data == b.data and a.quality == b.quality
    assert a.n_encodes <= 9 and b.n_encodes == 0


def test_cli_target_bpp(tmp_path):
    from PIL import Image

    src = tmp_path / "in.png"
    Image.fromarray(RGB).save(src)
    dst = tmp_path / "out.gu"
    args = ["encode", str(src), str(dst), "--target-bpp", "2", "--side-info", "auto"]
    assert cli.main(args) == 0
    assert _bpp(dst.stat().st_size) <= 2.0
    assert cli.main(args + ["--directional"]) == 0
    with pytest.raises(SystemExit):
        cli.main(["encode", str(src), str(dst), "--target-bpp", "2", "--quality", "50"])
    out = tmp_path / "out.bmp"
    assert cli.main(["decode", str(dst), "-o", str(out)]) == 0
    assert np.asarray(Image.open(out)).shape == RGB.shape
