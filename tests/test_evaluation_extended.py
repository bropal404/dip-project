# OWNER: Gopal
"""Extended metrics, BD-rate / statistics, analysis tables, sensitivity, dataset scripts."""

import csv

import numpy as np
import pytest

from evaluation import analysis, bdrate, metrics, plots, sensitivity
from evaluation.ocr import _edit_distance, word_error_rate
from lib.config import BlockClass
from scripts import make_dataset, make_synthetic_text
from tests.fakes import sample_image

RNG = np.random.default_rng(0)
IMG = np.clip(sample_image(64, 80).astype(float), 0, 255)


# --- metrics --------------------------------------------------------------------


def test_identity_values():
    assert metrics.y_psnr(IMG, IMG) == float("inf")
    assert metrics.ms_ssim(IMG, IMG) == pytest.approx(1.0)
    assert metrics.gmsd(IMG, IMG) == pytest.approx(0.0)
    assert metrics.ringing(IMG, IMG) == pytest.approx(0.0)


def test_metrics_order_noise_levels():
    small = IMG + RNG.normal(0, 2, IMG.shape)
    large = IMG + RNG.normal(0, 15, IMG.shape)
    assert metrics.y_psnr(IMG, small) > metrics.y_psnr(IMG, large)
    assert metrics.ms_ssim(IMG, small) > metrics.ms_ssim(IMG, large)
    assert metrics.gmsd(IMG, small) < metrics.gmsd(IMG, large)


def test_y_psnr_uses_bt601_luma():
    a = np.zeros((8, 8, 3))
    b = a.copy()
    b[..., 1] = 10.0  # green only: luma error 5.87
    assert metrics.y_psnr(a, b) == pytest.approx(20 * np.log10(255 / 5.87))


def test_ms_ssim_rejects_tiny_images():
    with pytest.raises(ValueError):
        metrics.ms_ssim(np.zeros((16, 16)), np.zeros((16, 16)))


def test_blocking_ratio_detects_grid_and_ignores_blur():
    smooth = np.tile(np.linspace(0, 255, 64), (64, 1))
    assert metrics.blocking_ratio(smooth) == pytest.approx(1.0, abs=0.01)
    blocky = np.kron(RNG.integers(0, 255, (8, 8)), np.ones((8, 8))).astype(float)
    assert metrics.blocking_ratio(blocky) > 50
    noisy = RNG.normal(128, 30, (64, 64))
    from scipy import ndimage

    blurred = ndimage.gaussian_filter(noisy, 2)
    assert metrics.blocking_ratio(blurred) == pytest.approx(1.0, abs=0.1)
    assert metrics.blocking_ratio(np.full((16, 16), 7.0)) == 1.0


def test_ringing_measures_band_only():
    img = np.zeros((40, 40))
    img[:, 20:] = 255.0
    rec = img.copy()
    rec[:, 22] += 10.0  # inside the 1..3 px band around the edge
    rec[:, 35] += 50.0  # far away: not counted
    value = metrics.ringing(img, rec)
    assert 0 < value < 10
    assert metrics.ringing(np.zeros((32, 32)), np.zeros((32, 32))) is None


def test_region_metrics_use_class_pixels_only():
    a = np.zeros((16, 16))
    b = a.copy()
    b[:8, :8] = 10.0  # error only in block (0, 0)
    classes = np.array([[BlockClass.EDGE_TEXT, BlockClass.FLAT], [BlockClass.FLAT] * 2], np.uint8)
    assert metrics.region_psnr(a, b, classes, BlockClass.EDGE_TEXT) == pytest.approx(
        20 * np.log10(25.5)
    )
    assert metrics.region_psnr(a, b, classes, BlockClass.FLAT) == float("inf")
    assert metrics.region_psnr(a, b, classes, BlockClass.TEXTURE) is None
    assert metrics.region_ssim(a, b, classes, BlockClass.FLAT) > metrics.region_ssim(
        a, b, classes, BlockClass.EDGE_TEXT
    )
    with pytest.raises(ValueError):
        metrics.region_psnr(a, b, classes[:1], BlockClass.FLAT)


def test_ssim_map_close_to_skimage():
    from skimage.metrics import structural_similarity

    noisy = IMG + RNG.normal(0, 8, IMG.shape)
    ref = structural_similarity(
        metrics.luma(IMG), metrics.luma(noisy), data_range=255, gaussian_weights=True,
        sigma=1.5, use_sample_covariance=False,
    )  # fmt: skip
    assert metrics.ssim_map(IMG, noisy).mean() == pytest.approx(ref, abs=0.01)


def test_word_error_rate_and_fast_edit_distance():
    assert word_error_rate("the cat sat", "the cat sat") == 0
    assert word_error_rate("a b c d", "a x c") == pytest.approx(0.5)
    assert _edit_distance("kitten", "sitting") == 3
    assert _edit_distance("", "abc") == 3
    with pytest.raises(ValueError):
        word_error_rate("   ", "x")


# --- BD-rate and statistics --------------------------------------------------------


R = np.array([0.25, 0.5, 1.0, 2.0, 3.0])
D = 30 + 4 * np.log2(R)


@pytest.mark.parametrize("method", ["pchip", "cubic"])
def test_bd_rate_hand_example(method):
    """same quality at 10% fewer bits -> BD-rate -10%; +0.5 dB everywhere -> BD-PSNR 0.5"""
    assert bdrate.bd_rate(R, D, 0.9 * R, D, method) == pytest.approx(-10.0, abs=1e-6)
    assert bdrate.bd_quality(R, D, R, D + 0.5, method) == pytest.approx(0.5, abs=1e-6)
    assert bdrate.bd_rate(R, D, R, D, method) == pytest.approx(0.0, abs=1e-9)


def test_bd_needs_overlap_and_points():
    assert bdrate.bd_rate(R[:3], D[:3], R[:3], D[:3]) is None
    assert bdrate.bd_rate(R, D, R, D + 100) is None  # no quality overlap
    with pytest.raises(ValueError):
        bdrate.bd_rate(R * 0, D, R, D)


def test_summarize_and_bootstrap():
    s = bdrate.summarize([-5, -3, -4, -1, 2, -6, -2, None])
    assert s["n"] == 7 and s["wins"] == 6 and s["median"] == -3
    assert s["ci_low"] <= s["median"] <= s["ci_high"]
    assert 0 < s["p_wilcoxon"] < 0.1
    assert bdrate.summarize([1.0, 2.0])["p_wilcoxon"] is None
    assert bdrate.summarize([])["n"] == 0
    assert bdrate.bootstrap_ci([1, 2, 3], seed=1) == bdrate.bootstrap_ci([1, 2, 3], seed=1)


# --- analysis tables ------------------------------------------------------------------


def _rows():
    rows = []
    for img, cat in (("a.png", "photo"), ("text_white_08px.png", "text_synthetic")):
        for config, factor in (("fixed", 1.0), ("adaptive", 0.9)):
            for q, r in zip(range(10, 60, 10), R, strict=True):
                rows.append({"image": img, "category": cat, "config": config, "mode": config,
                             "sweep": "quality", "target_bpp": None, "quality": q,
                             "bpp": r * factor, "y_psnr": 30 + 4 * np.log2(r), "gmsd": 0.1})  # fmt: skip
            rows.append({"image": img, "category": cat, "config": config, "mode": config,
                         "sweep": "target", "target_bpp": 0.5, "quality": 30, "bpp": 0.49,
                         "y_psnr": 31.0, "cer": 0.05 if config == "adaptive" else 0.2,
                         "bpp_luma_flat": 0.1, "bpp_luma_edge": 0.2, "bpp_luma_texture": 0.1,
                         "bpp_side": 0.01, "bpp_chroma": 0.05, "psnr_flat": 40.0,
                         "psnr_edge": 30.0, "psnr_texture": 28.0})  # fmt: skip
    return rows


def test_bd_summary_and_matched_table():
    table = analysis.bd_summary(_rows(), "fixed", ["fixed", "adaptive"], ["y_psnr"])
    assert {r["category"] for r in table} == {"photo", "text_synthetic"}
    assert all(r["bd_rate_median"] == pytest.approx(-10.0, abs=1e-6) for r in table)
    matched = analysis.matched_table(_rows(), ["y_psnr", "cer"])
    assert len(matched) == 4 and matched[0]["n"] == 1


def test_legibility_rule():
    rows = []
    for size, cer in ((6, 0.5), (7, 0.05), (8, 0.3), (9, 0.05), (10, 0.0)):
        rows.append({"image": f"x/text_white_{size:02d}px.png", "sweep": "target",
                     "config": "c", "target_bpp": 0.5, "cer": cer})  # fmt: skip
    (row,) = analysis.legibility(rows)
    assert row["min_legible_px"] == 9  # 7 px passes, but 8 px fails above it
    assert analysis.font_info("text_textured_12px") == ("textured", 12)
    assert analysis.font_info("kodim01") is None


def test_bit_allocation_and_write_table(tmp_path):
    alloc = analysis.bit_allocation(_rows())
    assert alloc[0]["bpp_luma_edge"] == pytest.approx(0.2)
    csv_path, md_path = analysis.write_table(alloc, tmp_path / "t" / "alloc", "Alloc")
    assert list(csv.DictReader(open(csv_path)))[0]["config"] in ("adaptive", "fixed")
    assert md_path.read_text().startswith("### Alloc")
    plots.plot_bit_allocation(alloc, 0.5, tmp_path / "alloc.png")
    plots.plot_region_quality(alloc, 0.5, tmp_path / "region.png")
    assert analysis.write_table([], tmp_path / "empty")[1].read_text().count("no data") == 1


def test_results_csv_roundtrip_and_rd_plot(tmp_path):
    rows = _rows()
    path = tmp_path / "results.csv"
    columns = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: ("" if r.get(k) is None else r[k]) for k in columns} for r in rows)
    loaded = analysis.load_results(path)
    assert isinstance(loaded[0]["bpp"], float) and loaded[0]["target_bpp"] is None
    out = plots.plot_rd_curves(path, "y_psnr", tmp_path / "rd.png", configs=["fixed"])
    assert out.stat().st_size > 0


# --- sensitivity / stability ------------------------------------------------------------


def test_sensitivity_and_class_statistics(tmp_path):
    from PIL import Image

    Image.fromarray(sample_image(48, 64)).save(tmp_path / "a.png")
    rows = [{"path": str(tmp_path / "a.png"), "category": "photo", "split": "calibration"}]
    result = sensitivity.run_sensitivity(
        rows, {}, "adaptive_no_filters", {"edge_directional": True}, [20, 40, 60, 80],
        factors=(0.5, 1.0), param_names=("flat_activity_max",), workers=1,
    )  # fmt: skip
    assert len(result) == 2 and all(r["bd_rate"] is not None for r in result)
    summary = sensitivity.summarize_sensitivity(result)
    assert len(summary) == 2
    plots.plot_sensitivity(summary, tmp_path / "sens.png")
    stats = sensitivity.class_statistics(rows, {})
    total = stats[0]["frac_flat"] + stats[0]["frac_edge"] + stats[0]["frac_texture"]
    assert total == pytest.approx(1.0)
    plots.plot_class_stability(sensitivity.summarize_classes(stats), tmp_path / "cls.png")
    with pytest.raises(ValueError):
        sensitivity.run_sensitivity(rows, {}, "fixed", {}, [10, 20], workers=1)


# --- dataset scripts -------------------------------------------------------------------


def test_kodak_split_is_fixed():
    assert make_dataset.kodak_split(1) == "calibration"
    assert make_dataset.kodak_split(2) == "test"
    assert sum(make_dataset.kodak_split(i) == "calibration" for i in range(1, 25)) == 6
    with pytest.raises(ValueError):
        make_dataset.kodak_split(25)


def test_fetch_kodak_rejects_tampered_file(tmp_path):
    (tmp_path / "calibration").mkdir()
    (tmp_path / "calibration" / "kodim01.png").write_bytes(b"not kodak")
    with pytest.raises(ValueError, match="SHA-256"):
        make_dataset.fetch_kodak(tmp_path, download=False)


def test_synthetic_text_is_deterministic(tmp_path):
    rgb, ref = make_synthetic_text.render(["hello world again"], 10, "textured", 1)
    rgb2, ref2 = make_synthetic_text.render(["hello world again"], 10, "textured", 1)
    assert np.array_equal(rgb, rgb2) and ref == ref2
    assert rgb.shape == (make_synthetic_text.HEIGHT, make_synthetic_text.WIDTH, 3)
    assert set(ref.split()) == {"hello", "world", "again"}
    rows = make_synthetic_text.generate(tmp_path)
    assert {r["split"] for r in rows} == {"calibration", "test"}
    assert all(r["category"] == "text_synthetic" for r in rows)
    path = make_dataset.write_manifest(rows, tmp_path / "m.csv")
    assert path.read_text().splitlines()[0] == "path,category,split,reference"
    with pytest.raises(ValueError):
        make_synthetic_text.background("plaid", 0)


def test_demo_compress_matched_bitrate():
    from scripts import demo

    rgb = sample_image(64, 80)
    result = demo.compress(rgb, 2.0, {})
    for key in demo.CODECS:
        assert result[key]["decoded"].shape == rgb.shape
        assert result[key]["bpp"] <= 2.0  # same budget for both
        assert 8 * len(result[key]["data"]) / (64 * 80) == pytest.approx(result[key]["bpp"])
    assert not result["baseline"]["bilevel_map"].any()
    assert demo.score_card(result).count("|") > 10
    for crop in demo.zoom(result, (0, 10_000)):  # far outside: clamped into the image
        assert crop.shape == (64 * demo.ZOOM, 80 * demo.ZOOM, 3)  # image smaller than CROP
    x, y = demo.default_center(result)
    assert 0 <= x < 80 and 0 <= y < 64
    assert all(m.shape == rgb.shape for m in (*demo.error_maps(result), demo.decision_map(result)))
    fig = demo.rd_curve(rgb, {}, result, qualities=(30, 70))
    assert len(fig.axes[0].lines) == 4  # 2 curves + 2 operating points
