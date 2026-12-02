"""Synthetic document pages (scripts/make_synthetic_docs.py) and the @original OCR reference."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation import experiments
from scripts import make_synthetic_docs as docs


def _fonts_installed() -> bool:
    try:
        for name in docs.FONTS:
            docs.font_path(name)
    except FileNotFoundError:
        return False
    return True


needs_fonts = pytest.mark.skipif(not _fonts_installed(), reason="DejaVu/Liberation fonts missing")


@needs_fonts
def test_render_page_is_deterministic_and_well_formed():
    a, text_a, meta_a = docs.render_page(123)
    b, text_b, meta_b = docs.render_page(123)
    assert a.shape == (docs.HEIGHT, docs.WIDTH, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b) and text_a == text_b and meta_a == meta_b
    assert docs.BODY_SIZES[0] <= meta_a["body_px"] <= docs.BODY_SIZES[1]
    assert meta_a["font"] in docs.FONTS
    lines = [line for line in text_a.splitlines() if line.strip()]
    assert len(lines) >= 5
    assert (a < 128).any() and (a > 200).any()  # dark text on light paper


@needs_fonts
def test_different_seeds_give_different_pages():
    assert docs.render_page(1)[1] != docs.render_page(2)[1]


@needs_fonts
def test_generate_writes_pages_text_meta_and_disjoint_splits(tmp_path):
    rows = docs.generate(tmp_path, n_test=3, n_calibration=2)
    assert [r["split"] for r in rows].count("test") == 3
    assert [r["split"] for r in rows].count("calibration") == 2
    assert {r["category"] for r in rows} == {docs.CATEGORY}
    for r in rows:
        assert (tmp_path / r["split"] / "meta.json").exists()
        assert open(r["reference"]).read().strip()
    texts = {r["split"]: set() for r in rows}
    for r in rows:
        texts[r["split"]].add(open(r["reference"]).read())
    assert not texts["test"] & texts["calibration"]


@needs_fonts
def test_main_writes_manifest(tmp_path):
    manifest = tmp_path / "m.csv"
    assert docs.main(["--out", str(tmp_path / "d"), "--manifest", str(manifest),
                      "--n-test", "1", "--n-calibration", "0"]) == 0  # fmt: skip
    lines = manifest.read_text().splitlines()
    assert lines[0].startswith("path,category,split") and len(lines) == 2


def test_main_rejects_negative_counts(tmp_path):
    assert docs.main(["--out", str(tmp_path), "--n-test", "-1"]) == 2


def test_reference_text_file_original_and_missing(tmp_path, monkeypatch):
    ref = tmp_path / "r.txt"
    ref.write_text("hello world\n")
    rgb = np.zeros((8, 8, 3), np.uint8)
    assert experiments.reference_text({"reference": str(ref)}, rgb, 1) == "hello world\n"
    assert experiments.reference_text({"reference": ""}, rgb, 1) is None
    assert experiments.reference_text({}, rgb, 1) is None
    monkeypatch.setattr(experiments, "ocr_available", lambda: True)
    monkeypatch.setattr(experiments, "ocr_text", lambda img, upscale=1: f"ocr x{upscale}")
    assert experiments.reference_text({"reference": "@original"}, rgb, 3) == "ocr x3"
    monkeypatch.setattr(experiments, "ocr_available", lambda: False)
    assert experiments.reference_text({"reference": "@original"}, rgb, 3) is None


def test_444_configs_load(tmp_path):
    cfg = tmp_path / "e.toml"
    cfg.write_text(
        '[experiment]\nmanifest = "m.csv"\nqualities = [50]\nconfigs = ["fixed_444", "adaptive_444"]\n'
        '[configs.fixed_444]\nmode = "fixed"\nchroma_subsample = false\n'
        '[configs.adaptive_444]\nmode = "adaptive_no_filters"\nchroma_subsample = false\n'
    )
    loaded = experiments.load_experiment_config(cfg)
    assert loaded["configs"]["fixed_444"]["params"]["chroma_subsample"] is False
    assert loaded["configs"]["adaptive_444"]["mode"] == "adaptive_no_filters"
