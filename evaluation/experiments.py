# OWNER: Ujjwal
"""Reproducible sweeps over image x configuration x quality.

Experiment config (TOML or JSON), see configs/experiment.toml:
    [experiment]  name, manifest, split, qualities, modes
    [codec]       CodecConfig overrides shared by every run (not quality / mode / filters)
Manifest CSV columns: path, category, split, reference (optional path to ground-truth text).
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import platform
import time
import tomllib
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from decoder.pipeline import decode_gu
from encoder.io import load_image
from encoder.pipeline import encode_image
from evaluation.metrics import blocking_metric, bpp, psnr, side_info_fraction, ssim
from evaluation.ocr import character_error_rate, ocr_available, ocr_text
from lib.config import CodecConfig, QuantMode

RESULT_COLUMNS = [
    "image", "category", "config", "quality", "total_bytes", "side_info_bytes", "bpp",
    "side_info_fraction", "psnr", "ssim", "blocking", "cer", "encode_s", "decode_s",
]  # fmt: skip

_RESERVED_PARAMS = {"quality", "quant_mode", "deblocking", "bilateral_texture"}
_PACKAGES = ["numpy", "scipy", "scikit-image", "pillow", "matplotlib", "pytesseract"]


def load_experiment_config(path: str | Path) -> dict:
    """
    Input:  path - TOML/JSON experiment config (image manifest, qualities, modes, filter flags,
            codec parameters).
    Output: dict with validated fields: name, manifest, split, qualities, modes, params.
            Raise ValueError on missing/invalid fields.
    """
    path = Path(path)
    raw = path.read_bytes()
    try:
        data = tomllib.loads(raw.decode()) if path.suffix == ".toml" else json.loads(raw)
    except (tomllib.TOMLDecodeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot parse experiment config {path}: {exc}") from exc
    exp = data.get("experiment")
    if not isinstance(exp, dict):
        raise ValueError("config needs an [experiment] table")
    for key in ("manifest", "qualities", "modes"):
        if key not in exp:
            raise ValueError(f"[experiment] is missing {key!r}")
    qualities = exp["qualities"]
    if not (
        isinstance(qualities, list)
        and qualities
        and all(isinstance(q, int) and 1 <= q <= 100 for q in qualities)
    ):
        raise ValueError("qualities must be a non-empty list of ints in [1, 100]")
    valid_modes = {m.value for m in QuantMode}
    modes = exp["modes"]
    if not (isinstance(modes, list) and modes and all(m in valid_modes for m in modes)):
        raise ValueError(f"modes must be a non-empty list drawn from {sorted(valid_modes)}")
    split = exp.get("split", "test")
    if split not in ("test", "calibration"):
        raise ValueError("split must be 'test' or 'calibration'")
    params = dict(data.get("codec", {}))
    field_names = {f.name for f in dataclasses.fields(CodecConfig)}
    for key in params:
        if key not in field_names:
            raise ValueError(f"[codec] has unknown CodecConfig field {key!r}")
        if key in _RESERVED_PARAMS:
            raise ValueError(f"[codec] must not set {key!r}; it is controlled by the sweep")
    CodecConfig(**params).validate()
    return {
        "name": str(exp.get("name", path.stem)),
        "manifest": str(exp["manifest"]),
        "split": split,
        "qualities": list(qualities),
        "modes": list(modes),
        "params": params,
    }


def read_manifest(manifest: str | Path, split: str | None = None) -> list[dict]:
    """Rows of the manifest CSV (path, category, split, reference), optionally one split.

    Relative image / reference paths are resolved against the current directory.
    """
    with open(manifest, newline="") as fh:
        reader = csv.DictReader(fh)
        missing = {"path", "category", "split"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest {manifest} is missing columns {sorted(missing)}")
        rows = [{k: (v or "").strip() for k, v in row.items() if k is not None} for row in reader]
    return [r for r in rows if split is None or r["split"] == split]


def run_single(
    image_path: str | Path,
    config_name: str,
    quality: int,
    params: dict,
    category: str = "",
    reference_text: str | None = None,
) -> dict:
    """
    Input:  image_path; config_name - "fixed" | "activity_only" | "adaptive_no_filters" |
            "full_pipeline"; quality; params - codec parameters.
            Build the codec config with CodecConfig.for_experiment(QuantMode(config_name),
            quality, **params) so filters follow the mode.
            category / reference_text are optional extras (manifest category; ground-truth
            text for OCR on text-bearing images).
    Output: one result row: image, category, config, quality, total_bytes, side_info_bytes,
            bpp, side_info_fraction, psnr, ssim, blocking, cer (or None), encode_s, decode_s.
            total_bytes covers the whole file (header + side info + payload).
    """
    rgb = load_image(image_path)
    cfg = CodecConfig.for_experiment(QuantMode(config_name), quality, **params)
    t0 = time.perf_counter()
    data, info = encode_image(rgb, cfg)
    t1 = time.perf_counter()
    decoded, _ = decode_gu(data, cfg)
    t2 = time.perf_counter()
    height, width, _ = rgb.shape
    cer = None
    if reference_text is not None and ocr_available():
        cer = character_error_rate(reference_text, ocr_text(decoded) or "")
    return {
        "image": str(image_path),
        "category": category,
        "config": config_name,
        "quality": quality,
        "total_bytes": info["total_bytes"],
        "side_info_bytes": info["side_info_bytes"],
        "bpp": bpp(info["total_bytes"], height, width),
        "side_info_fraction": side_info_fraction(info["side_info_bytes"], info["total_bytes"]),
        "psnr": psnr(rgb, decoded),
        "ssim": ssim(rgb, decoded),
        "blocking": blocking_metric(decoded),
        "cer": cer,
        "encode_s": t1 - t0,
        "decode_s": t2 - t1,
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def run_sweep(config: dict, out_dir: str | Path) -> Path:
    """
    Input:  config - from load_experiment_config; out_dir - results directory.
    Output: path to results CSV (out_dir/results.csv). Also writes out_dir/manifest.json
            (config, image list with SHA-256, package versions, UTC timestamp).
    """
    rows = read_manifest(config["manifest"], config["split"])
    if not rows:
        raise ValueError(
            f"manifest {config['manifest']} has no images in split {config['split']!r}"
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows:
        reference = Path(row["reference"]).read_text() if row.get("reference") else None
        for mode in config["modes"]:
            for quality in config["qualities"]:
                results.append(
                    run_single(
                        row["path"], mode, quality, config["params"], row["category"], reference
                    )
                )
    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {k: ("" if r[k] is None else r[k]) for k in RESULT_COLUMNS} for r in results
        )
    manifest = {
        "config": config,
        "images": [
            {"path": r["path"], "category": r["category"], "sha256": _sha256(Path(r["path"]))}
            for r in rows
        ],
        "versions": _versions(),
        "ocr_available": ocr_available(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return csv_path
