# OWNER: Gopal
"""Tests for evaluation.compare and the CLI compare command."""

import numpy as np
import pytest
from PIL import Image

from evaluation.compare import highlight_diff, manhattan_diff, to_gray
from scripts.cli import main


def _imgs():
    a = np.full((4, 5, 3), (100, 150, 200), np.uint8)
    b = a.copy()
    b[0, 0] = (110, 140, 205)  # |10| + |10| + |5| = 25
    b[1, 1] = (0, 0, 0)  # 450
    return a, b


def test_manhattan_diff():
    a, b = _imgs()
    d = manhattan_diff(a, b)
    assert d.shape == (4, 5) and d[0, 0] == 25 and d[1, 1] == 450 and d[2, 2] == 0
    assert (
        manhattan_diff(np.zeros((1, 1, 3), np.uint8), np.full((1, 1, 3), 255, np.uint8))[0, 0]
        == 765
    )


def test_to_gray_bt601():
    assert to_gray(np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)).tolist() == [
        [76, 150, 29]
    ]


def test_highlight_unchanged_is_gray_and_peak_is_red():
    a, b = _imgs()
    out, st = highlight_diff(a, b)
    assert out.shape == a.shape and out.dtype == np.uint8
    gray = to_gray(a)[2, 2]
    assert out[2, 2].tolist() == [gray] * 3
    assert out[1, 1].tolist() == [255, 0, 0]  # largest diff -> full red
    assert 0 < out[0, 0, 1] < gray and out[0, 0, 0] > gray  # partial red
    assert st["max_diff"] == 450 and st["changed_fraction"] == pytest.approx(2 / 20)


def test_fixed_max_diff_scales_intensity():
    a, b = _imgs()
    out, _ = highlight_diff(a, b, max_diff=765)
    assert out[1, 1, 1] > 0  # 450/765 is not full red


def test_identical_images():
    a, _ = _imgs()
    out, st = highlight_diff(a, a)
    assert st["psnr"] == float("inf") and st["changed_fraction"] == 0
    assert (out[..., 0] == out[..., 1]).all()


def test_errors():
    a, _ = _imgs()
    with pytest.raises(ValueError, match="sizes differ"):
        manhattan_diff(a, a[:2])
    with pytest.raises(ValueError):
        highlight_diff(a, a, max_diff=0)
    with pytest.raises(ValueError):
        manhattan_diff(a[..., 0], a[..., 0])


def test_cli_compare(tmp_path, capsys):
    a, b = _imgs()
    Image.fromarray(a).save(tmp_path / "a.bmp")
    Image.fromarray(b).save(tmp_path / "b.bmp")
    out = tmp_path / "d.png"
    assert main(["compare", str(tmp_path / "a.bmp"), str(tmp_path / "b.bmp"), "-o", str(out)]) == 0
    assert out.exists() and "changed 10.0%" in capsys.readouterr().out
    assert main(["compare", str(tmp_path / "a.bmp"), str(tmp_path / "b.bmp")]) == 1  # no output
