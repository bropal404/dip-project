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
