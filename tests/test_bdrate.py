# OWNER: Ujjwal
"""Tests for evaluation.bdrate (Bjøntegaard metrics and summary tables)."""

from __future__ import annotations

import csv

import numpy as np
import pytest

from evaluation import bdrate

BPP = np.array([0.1, 0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5])


def _psnr(bpp: np.ndarray) -> np.ndarray:
    return 20 + 8 * np.log2(bpp * 4)


def test_identical_curves_give_zero():
    """identical anchor and test curves -> BD-rate 0 % and BD-metric 0"""
    psnr = _psnr(BPP)
    assert bdrate.bd_rate(BPP, psnr, BPP, psnr) == pytest.approx(0, abs=1e-9)
    assert bdrate.bd_metric(BPP, psnr, BPP, psnr) == pytest.approx(0, abs=1e-9)


def test_ten_percent_fewer_bits():
    """every rate x0.9 at the same quality -> BD-rate -10 %, BD-PSNR positive"""
    psnr = _psnr(BPP)
    assert bdrate.bd_rate(BPP, psnr, BPP * 0.9, psnr) == pytest.approx(-10, abs=1e-6)
    assert bdrate.bd_metric(BPP, psnr, BPP * 0.9, psnr) == pytest.approx(
        -8 * np.log2(0.9), abs=1e-6
    )


def test_one_db_shift():
    """test curve +1 dB at every rate -> BD-PSNR +1, BD-rate negative"""
    psnr = _psnr(BPP)
    assert bdrate.bd_metric(BPP, psnr, BPP, psnr + 1) == pytest.approx(1, abs=1e-6)
    assert bdrate.bd_rate(BPP, psnr, BPP, psnr + 1) < 0


def test_unsorted_input_is_sorted():
    """point order does not matter"""
    psnr = _psnr(BPP)
    perm = np.random.default_rng(0).permutation(BPP.size)
    assert bdrate.bd_rate(BPP, psnr, BPP[perm] * 0.9, psnr[perm]) == pytest.approx(-10, abs=1e-6)


@pytest.mark.parametrize("fn", [bdrate.bd_rate, bdrate.bd_metric])
def test_validation_errors(fn):
    """too few points, no overlap, duplicates, non-finite, non-positive rates -> ValueError"""
    psnr = _psnr(BPP)
    with pytest.raises(ValueError, match="at least 4"):
        fn(BPP[:3], psnr[:3], BPP, psnr)
    with pytest.raises(ValueError, match="overlap"):
        fn(BPP[:4], psnr[:4], BPP[-4:] * 10, psnr[-4:] + 30)
    dup_bpp = BPP.copy()
    dup_bpp[1] = dup_bpp[0]
    dup_psnr = psnr.copy()
    dup_psnr[1] = dup_psnr[0]
    with pytest.raises(ValueError, match="duplicate"):
        fn(dup_bpp, dup_psnr, BPP, psnr)
    bad = psnr.copy()
    bad[2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fn(BPP, bad, BPP, psnr)
    with pytest.raises(ValueError, match="> 0"):
        fn(BPP - 0.2, psnr, BPP, psnr)


def test_duplicate_metric_only_rejected_by_bd_rate():
    """flat metric segment (duplicate PSNR at different rates) is an error for BD-rate"""
    psnr = _psnr(BPP)
    psnr[3] = psnr[2]
    with pytest.raises(ValueError, match="duplicate metric"):
        bdrate.bd_rate(BPP, psnr, BPP, _psnr(BPP))


def _synthetic_csv(path):
    columns = [
        "image", "category", "config", "quality", "total_bytes", "side_info_bytes", "bpp",
        "side_info_fraction", "psnr", "y_psnr", "ssim", "blocking", "cer", "encode_s", "decode_s",
    ]  # fmt: skip
    qualities = [10, 30, 50, 70, 90]
    base_bpp = np.array([0.2, 0.4, 0.7, 1.1, 1.8])
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for category, offset in [("doc", 0.0), ("photo", -2.0)]:
            for k in range(2):
                image = f"{category}_{k}.png"
                for config, scale in [("fixed", 1.0), ("adaptive_no_filters", 0.9)]:
                    for q, b in zip(qualities, base_bpp, strict=True):
                        bpp = b * scale * (1 + 0.1 * k)
                        psnr = float(_psnr(np.array(b * (1 + 0.1 * k)))) + offset
                        missing_y = category == "photo" and k == 1
                        writer.writerow({
                            "image": image, "category": category, "config": config,
                            "quality": q, "total_bytes": int(bpp * 1000),
                            "side_info_bytes": 10, "bpp": bpp,
                            "side_info_fraction": 10 / max(int(bpp * 1000), 1),
                            "psnr": psnr, "y_psnr": "" if missing_y else psnr + 1,
                            "ssim": 1 - 0.5 * np.exp(-2 * b), "blocking": 1.0 / q, "cer": "",
                            "encode_s": 0.1, "decode_s": 0.1,
                        })  # fmt: skip


def test_write_summary(tmp_path):
    """summary files are written with expected headers and ~-10 % BD-rate"""
    results = tmp_path / "results.csv"
    _synthetic_csv(results)
    rows = bdrate.load_results(results)
    assert rows[0]["quality"] == 10 and rows[0]["cer"] is None and isinstance(rows[0]["bpp"], float)

    paths = bdrate.write_summary(results, tmp_path / "summary")
    assert set(paths) == {"bd_csv", "bd_md", "category_csv", "category_md"}
    assert all(p.exists() and p.stat().st_size > 0 for p in paths.values())

    bd = list(csv.DictReader(open(paths["bd_csv"])))
    assert list(bd[0]) == [
        "category", "config", "n_images",
        "bd_rate_psnr", "bd_psnr", "n_psnr",
        "bd_rate_y_psnr", "bd_y_psnr", "n_y_psnr",
        "bd_rate_ssim", "bd_ssim", "n_ssim",
    ]  # fmt: skip
    assert [(r["category"], r["config"]) for r in bd] == [
        ("doc", "adaptive_no_filters"),
        ("photo", "adaptive_no_filters"),
    ]
    by_cat = {r["category"]: r for r in bd}
    for r in bd:
        assert r["n_images"] == "2" and r["n_psnr"] == "2"
        assert float(r["bd_rate_psnr"]) == pytest.approx(-10, abs=1e-6)
        assert float(r["bd_psnr"]) > 0
        assert float(r["bd_rate_ssim"]) < 0 and float(r["bd_ssim"]) > 0
    assert by_cat["doc"]["n_y_psnr"] == "2" and by_cat["photo"]["n_y_psnr"] == "1"
    assert float(by_cat["photo"]["bd_rate_y_psnr"]) == pytest.approx(-10, abs=1e-6)

    cat = list(csv.DictReader(open(paths["category_csv"])))
    assert list(cat[0]) == [
        "category", "config", "quality", "n_images",
        "bpp", "psnr", "y_psnr", "ssim", "blocking", "side_info_fraction", "cer",
    ]  # fmt: skip
    assert len(cat) == 2 * 2 * 5
    assert all(r["cer"] == "" for r in cat)
    first = cat[0]
    assert (first["category"], first["config"], first["quality"]) == (
        "doc", "adaptive_no_filters", "10",
    )  # fmt: skip
    assert float(first["bpp"]) == pytest.approx(0.2 * 0.9 * 1.05)

    md = paths["bd_md"].read_text()
    assert "## doc" in md and "## photo" in md and "Anchor: `fixed`" in md
    assert "-10.0 %" in md and " dB" in md
    cat_md = paths["category_md"].read_text()
    assert "—" in cat_md and "| config | quality |" in cat_md


def test_bd_table_skips_missing_anchor_and_short_curves():
    """images without an anchor curve or with too few points are not counted"""
    rows = []
    for config, n in [("fixed", 5), ("test", 3)]:
        for b in BPP[:n]:
            rows.append({"image": "a", "category": "x", "config": config, "bpp": b,
                         "psnr": float(_psnr(np.array(b)))})  # fmt: skip
    rows.append({"image": "b", "category": "x", "config": "test", "bpp": 1.0, "psnr": 30.0})
    (out,) = bdrate.bd_table(rows, metrics=("psnr", "ssim"))
    assert out["n_images"] == 2 and out["n_psnr"] == 0
    assert out["bd_rate_psnr"] is None and out["bd_psnr"] is None
    assert "bd_ssim" not in out
