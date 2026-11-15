# OWNER: Ujjwal
"""Tests for evaluation.experiments, evaluation.plots and scripts.calibrate."""

import csv
import json

import numpy as np
import pytest
from PIL import Image

from evaluation import experiments, plots
from scripts import calibrate


def _write(tmp_path, text, name="exp.toml"):
    path = tmp_path / name
    path.write_text(text)
    return path


GOOD = """
[experiment]
manifest = "data/manifest.csv"
qualities = [20, 50]
modes = ["fixed", "adaptive_no_filters"]
[codec]
scale_formula = "literal"
"""


def test_load_config_valid(tmp_path):
    """valid TOML and JSON configs load with defaults filled in"""
    cfg = experiments.load_experiment_config(_write(tmp_path, GOOD))
    assert cfg["qualities"] == [20, 50] and cfg["split"] == "test"
    assert cfg["params"] == {"scale_formula": "literal"}
    as_json = {"experiment": {"manifest": "m.csv", "qualities": [50], "modes": ["fixed"]}}
    path = _write(tmp_path, json.dumps(as_json), "exp.json")
    assert experiments.load_experiment_config(path)["modes"] == ["fixed"]


@pytest.mark.parametrize(
    "text",
    [
        GOOD.replace("[20, 50]", "[0]"),
        GOOD.replace('"fixed"', '"bogus"'),
        GOOD.replace("scale_formula", "not_a_field"),
        GOOD.replace("scale_formula", "quality"),
        GOOD.replace("manifest", "mani"),
        GOOD.replace('"literal"', '"nope"'),
        "this is = = not toml",
    ],
)
def test_load_config_invalid(tmp_path, text):
    """missing / invalid fields raise ValueError"""
    with pytest.raises(ValueError):
        experiments.load_experiment_config(_write(tmp_path, text))


def test_run_sweep_with_fake_codec(monkeypatch, tmp_path):
    """one row per image x mode x quality, CSV + run manifest written"""
    img = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    Image.fromarray(img).save(tmp_path / "a.png")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        f"path,category,split\n{tmp_path / 'a.png'},photo,test\nx.png,doc,calibration\n"
    )
    monkeypatch.setattr(
        experiments,
        "encode_image",
        lambda rgb, cfg: (b"x" * 100, {"total_bytes": 100, "side_info_bytes": 10}),
    )
    monkeypatch.setattr(experiments, "side_info_fraction", lambda side, total: side / total)
    monkeypatch.setattr(experiments, "decode_gu", lambda data, cfg: (rgb_noisy(img), {}))
    config = {
        "name": "t", "manifest": str(manifest), "split": "test",
        "qualities": [30, 60], "modes": ["fixed", "full_pipeline"], "params": {},
    }  # fmt: skip
    csv_path = experiments.run_sweep(config, tmp_path / "out")
    rows = list(csv.DictReader(open(csv_path)))
    assert len(rows) == 4
    assert {r["category"] for r in rows} == {"photo"}
    assert float(rows[0]["bpp"]) == pytest.approx(100 * 8 / 256)
    assert float(rows[0]["side_info_fraction"]) == pytest.approx(0.1)
    meta = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert meta["images"][0]["category"] == "photo" and len(meta["images"][0]["sha256"]) == 64
    plots.plot_rd_curves(csv_path, "psnr", tmp_path / "out" / "rd.png")
    assert (tmp_path / "out" / "rd.png").stat().st_size > 0


def rgb_noisy(img):
    return np.clip(img.astype(int) + 3, 0, 255).astype(np.uint8)


def test_plot_rd_rejects_bad_metric(tmp_path):
    """unknown metric raises ValueError"""
    with pytest.raises(ValueError):
        plots.plot_rd_curves(tmp_path / "none.csv", "mse", tmp_path / "x.png")


def test_class_map_and_crops(tmp_path):
    """class-map overlay and crop figures are written; bad boxes raise"""
    rgb = np.random.default_rng(1).integers(0, 256, (21, 30, 3), dtype=np.uint8)
    class_map = np.random.default_rng(2).integers(0, 3, (3, 4)).astype(np.uint8)
    assert plots.plot_class_map(rgb, class_map, tmp_path / "c" / "cm.png").stat().st_size > 0
    out = plots.save_crops({"a": rgb, "b": rgb}, (2, 3, 8, 8), tmp_path / "crops.png")
    assert out.stat().st_size > 0
    with pytest.raises(ValueError):
        plots.save_crops({"a": rgb}, (20, 0, 8, 8), tmp_path / "bad.png")
    with pytest.raises(ValueError):
        plots.plot_class_map(rgb, np.zeros((1, 1), np.uint8), tmp_path / "bad2.png")


def test_calibrate_proposes_thresholds(tmp_path):
    """calibration on a folder of synthetic images writes JSON + histogram; refuses data/test"""
    rng = np.random.default_rng(3)
    folder = tmp_path / "cal"
    folder.mkdir()
    for i in range(3):
        img = np.full((64, 64, 3), 240, dtype=np.uint8)
        img[8:56:8, 4:60] = 0  # text-like rules on a white page
        img[40:, :] = rng.integers(0, 256, (24, 64, 3), dtype=np.uint8)  # noisy photo band
        Image.fromarray(img).save(folder / f"i{i}.png")
    out = tmp_path / "res" / "cal.json"
    assert calibrate.main([str(folder), "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["n_images"] == 3 and result["n_blocks"] == 3 * 64
    assert result["flat_activity_max"] > 0
    assert 0 <= result["edge_text_edge_density_min"] <= 1
    assert (tmp_path / "res" / "cal_hist.png").exists()
    test_dir = tmp_path / "data" / "test"
    test_dir.mkdir(parents=True)
    with pytest.raises(ValueError):
        calibrate.collect_features(test_dir)
    with pytest.raises(ValueError):
        calibrate.collect_features(folder / "..")  # no images directly inside tmp_path


VARIANTS = GOOD + """
[variants.fixed_deblock]
mode = "fixed"
deblocking = true
[variants.adaptive_444]
mode = "adaptive_no_filters"
chroma_subsample = false
"""


def test_load_config_variants(tmp_path):
    """[variants.*] tables load; filter switches are allowed there, not in [codec]"""
    cfg = experiments.load_experiment_config(_write(tmp_path, VARIANTS))
    assert cfg["variants"]["fixed_deblock"] == {"mode": "fixed", "params": {"deblocking": True}}
    assert cfg["variants"]["adaptive_444"]["params"] == {"chroma_subsample": False}
    assert experiments.load_experiment_config(_write(tmp_path, GOOD))["variants"] == {}


@pytest.mark.parametrize(
    "extra",
    [
        '[variants.fixed]\nmode = "fixed"\n',  # clashes with a mode name
        '[variants.v]\nmode = "bogus"\n',
        "[variants.v]\ndeblocking = true\n",  # missing mode
        '[variants.v]\nmode = "fixed"\nquality = 10\n',
        '[variants.v]\nmode = "fixed"\nnot_a_field = 1\n',
        '[variants.v]\nmode = "fixed"\nbilateral_window = 4\n',  # fails CodecConfig.validate
    ],
)
def test_load_config_invalid_variants(tmp_path, extra):
    """bad variant tables raise ValueError"""
    with pytest.raises(ValueError):
        experiments.load_experiment_config(_write(tmp_path, GOOD + extra))


def test_load_config_rejects_filters_in_codec(tmp_path):
    """[codec] still may not set the decode-time filter switches"""
    with pytest.raises(ValueError):
        experiments.load_experiment_config(_write(tmp_path, GOOD + "deblocking = true\n"))


def test_build_config_filter_override():
    """filters follow the mode unless params override them"""
    assert experiments.build_config("fixed", 50, {}).deblocking is False
    assert experiments.build_config("full_pipeline", 50, {}).bilateral_texture is True
    cfg = experiments.build_config("fixed", 50, {"deblocking": True, "chroma_subsample": False})
    assert cfg.deblocking is True and cfg.bilateral_texture is False
    assert cfg.chroma_subsample is False and cfg.quant_mode.value == "fixed"


def test_run_sweep_variants_and_y_psnr(monkeypatch, tmp_path):
    """variants appear under their own label with their settings; y_psnr is recorded"""
    img = np.random.default_rng(4).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    Image.fromarray(img).save(tmp_path / "a.png")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"path,category,split\n{tmp_path / 'a.png'},photo,test\n")
    seen = []

    def fake_encode(rgb, cfg):
        seen.append((cfg.quant_mode.value, cfg.deblocking, cfg.chroma_subsample))
        return b"x" * 50, {"total_bytes": 50, "side_info_bytes": 0}

    monkeypatch.setattr(experiments, "encode_image", fake_encode)
    monkeypatch.setattr(experiments, "decode_gu", lambda data, cfg: (rgb_noisy(img), {}))
    config = experiments.load_experiment_config(_write(tmp_path, VARIANTS))
    config["manifest"] = str(manifest)
    rows = list(csv.DictReader(open(experiments.run_sweep(config, tmp_path / "out"))))
    labels = [r["config"] for r in rows]
    assert labels == ["fixed"] * 2 + ["adaptive_no_filters"] * 2 + ["fixed_deblock"] * 2 + [
        "adaptive_444"
    ] * 2
    assert ("fixed", True, True) in seen and ("adaptive_no_filters", False, False) in seen
    assert all(float(r["y_psnr"]) > 30 for r in rows)  # +3 on every channel -> small luma error


def test_reference_text_sources(monkeypatch, tmp_path):
    """reference: none, a .txt file, or OCR of the original (skipped when OCR is missing)"""
    txt = tmp_path / "ref.txt"
    txt.write_text("hello world")
    assert experiments._reference_text({"path": "a.png", "reference": ""}) is None
    assert experiments._reference_text({"path": "a.png", "reference": str(txt)}) == "hello world"
    img = np.zeros((8, 8, 3), np.uint8)
    Image.fromarray(img).save(tmp_path / "a.png")
    row = {"path": str(tmp_path / "a.png"), "reference": experiments.ORIGINAL_REFERENCE}
    monkeypatch.setattr(experiments, "ocr_available", lambda: False)
    assert experiments._reference_text(row) is None
    monkeypatch.setattr(experiments, "ocr_available", lambda: True)
    monkeypatch.setattr(experiments, "ocr_text", lambda rgb: "Lorem ipsum\n")
    assert experiments._reference_text(row) == "Lorem ipsum\n"
    monkeypatch.setattr(experiments, "ocr_text", lambda rgb: "  \n")
    assert experiments._reference_text(row) is None


def test_interpolate_at_bpp():
    """metric is interpolated in log(bpp) per (image, config); out-of-range targets give None"""
    rows = [
        {"image": "a", "category": "doc", "config": "fixed", "bpp": "0.5", "cer": "0.4"},
        {"image": "a", "category": "doc", "config": "fixed", "bpp": "2.0", "cer": "0.0"},
        {"image": "a", "category": "doc", "config": "fixed", "bpp": "1.0", "cer": ""},
        {"image": "a", "category": "doc", "config": "adaptive", "bpp": "1.0", "cer": "0.1"},
    ]
    out = experiments.interpolate_at_bpp(rows, "cer", [1.0, 4.0])
    by = {(r["config"], r["target_bpp"]): r["cer"] for r in out}
    assert by[("fixed", 1.0)] == pytest.approx(0.2)  # halfway between 0.5 and 2.0 in log scale
    assert by[("fixed", 4.0)] is None
    assert by[("adaptive", 1.0)] is None  # a single point is not a curve
    assert out[0]["category"] == "doc"
    with pytest.raises(ValueError):
        experiments.interpolate_at_bpp(rows, "cer", [])
