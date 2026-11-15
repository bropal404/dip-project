# OWNER: Ujjwal
"""Reproducible sweeps over image x configuration x quality.

Experiment config (TOML or JSON), see configs/experiment.toml:
    [experiment]       name, manifest, split, qualities, modes
    [codec]            CodecConfig overrides shared by every run (not quality / mode / filters)
    [variants.<name>]  optional extra arms: mode = "<QuantMode value>" plus CodecConfig overrides
                       applied on top of [codec]. Unlike [codec], a variant may set the decode-time
                       filter switches (deblocking, bilateral_texture), e.g. fixed + deblocking.
                       Results use <name> as the config label.
Manifest CSV columns: path, category, split, reference (optional). reference is either a path to a
ground-truth .txt file, or ORIGINAL_REFERENCE ("@original") to use OCR of the uncompressed image as
the reference (measures OCR drift caused by compression).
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

import numpy as np

from decoder.pipeline import decode_gu
from encoder.color import rgb_to_ycbcr
from encoder.io import load_image
from encoder.pipeline import encode_image
from evaluation.metrics import blocking_metric, bpp, psnr, side_info_fraction, ssim
from evaluation.ocr import character_error_rate, ocr_available, ocr_text
from lib.config import CodecConfig, QuantMode

RESULT_COLUMNS = [
    "image", "category", "config", "quality", "total_bytes", "side_info_bytes", "bpp",
    "side_info_fraction", "psnr", "y_psnr", "ssim", "blocking", "cer", "encode_s", "decode_s",
]  # fmt: skip

ORIGINAL_REFERENCE = "@original"
_FILTER_PARAMS = {"deblocking", "bilateral_texture"}
_RESERVED_PARAMS = {"quality", "quant_mode"} | _FILTER_PARAMS
_PACKAGES = ["numpy", "scipy", "scikit-image", "pillow", "matplotlib", "pytesseract"]


def _check_params(params: dict, where: str, allow_filters: bool = False) -> None:
    field_names = {f.name for f in dataclasses.fields(CodecConfig)}
    reserved = _RESERVED_PARAMS - (_FILTER_PARAMS if allow_filters else set())
    for key in params:
        if key not in field_names:
            raise ValueError(f"{where} has unknown CodecConfig field {key!r}")
        if key in reserved:
            raise ValueError(f"{where} must not set {key!r}; it is controlled by the sweep")


def build_config(mode: str, quality: int, params: dict) -> CodecConfig:
    """
    Input:  mode - QuantMode value; quality - 1..100; params - CodecConfig overrides, which may
            include the filter switches (deblocking, bilateral_texture) for variants.
    Output: validated CodecConfig. Filters follow mode.post_filters unless params override them.
    """
    base = {k: v for k, v in params.items() if k not in _FILTER_PARAMS}
    filters = {k: v for k, v in params.items() if k in _FILTER_PARAMS}
    cfg = CodecConfig.for_experiment(QuantMode(mode), quality, **base)
    if filters:
        cfg = dataclasses.replace(cfg, **filters)
        cfg.validate()
    return cfg


def _y_psnr(original: np.ndarray, decoded: np.ndarray) -> float:
    """PSNR of the BT.601 luma channel only."""
    return psnr(rgb_to_ycbcr(original)[..., 0], rgb_to_ycbcr(decoded)[..., 0])


def _load_variants(raw: object, modes: list[str]) -> dict:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("[variants] must be a table of named variants")
    valid_modes = {m.value for m in QuantMode}
    variants = {}
    for name, spec in raw.items():
        if name in valid_modes or name in modes:
            raise ValueError(f"variant name {name!r} clashes with a mode name")
        if not isinstance(spec, dict) or spec.get("mode") not in valid_modes:
            raise ValueError(f"variant {name!r} needs mode = one of {sorted(valid_modes)}")
        params = {k: v for k, v in spec.items() if k != "mode"}
        _check_params(params, f"[variants.{name}]", allow_filters=True)
        variants[name] = {"mode": spec["mode"], "params": params}
    return variants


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
    _check_params(params, "[codec]")
    CodecConfig(**params).validate()
    variants = _load_variants(data.get("variants"), modes)
    for name, spec in variants.items():
        try:
            build_config(spec["mode"], qualities[0], {**params, **spec["params"]})
        except (TypeError, ValueError) as exc:
            raise ValueError(f"variant {name!r} is invalid: {exc}") from exc
    return {
        "name": str(exp.get("name", path.stem)),
        "manifest": str(exp["manifest"]),
        "split": split,
        "qualities": list(qualities),
        "modes": list(modes),
        "params": params,
        "variants": variants,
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
            The codec config is built with build_config(config_name, quality, params), i.e.
            CodecConfig.for_experiment so filters follow the mode, unless params set
            deblocking / bilateral_texture explicitly (variants).
            category / reference_text are optional extras (manifest category; reference
            text for OCR on text-bearing images).
    Output: one result row: image, category, config, quality, total_bytes, side_info_bytes,
            bpp, side_info_fraction, psnr, y_psnr, ssim, blocking, cer (or None), encode_s,
            decode_s. total_bytes covers the whole file (header + side info + payload).
    """
    rgb = load_image(image_path)
    cfg = build_config(config_name, quality, params)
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
        "y_psnr": _y_psnr(rgb, decoded),
        "ssim": ssim(rgb, decoded),
        "blocking": blocking_metric(decoded),
        "cer": cer,
        "encode_s": t1 - t0,
        "decode_s": t2 - t1,
    }


def _reference_text(row: dict) -> str | None:
    """Reference text for one manifest row: a .txt file, OCR of the original, or None."""
    ref = row.get("reference") or ""
    if not ref:
        return None
    if ref == ORIGINAL_REFERENCE:
        if not ocr_available():
            return None
        text = ocr_text(load_image(row["path"])) or ""
        return text if text.split() else None  # nothing recognized -> no usable reference
    return Path(ref).read_text()


def interpolate_at_bpp(
    results: list[dict], metric: str, targets: list[float]
) -> list[dict]:
    """
    Input:  results - result rows (dicts with image, category, config, bpp and metric; values
            may be strings as read from results.csv; empty / None values are skipped).
            metric - column to interpolate, e.g. "cer"; targets - bpp values.
    Output: rows {image, category, config, target_bpp, <metric>} with the metric linearly
            interpolated against log(bpp) along each (image, config) RD curve, so methods can
            be compared at matched bitrate. <metric> is None when the target lies outside the
            curve's bpp range or the curve has fewer than 2 usable points.
    """
    if not targets or any(t <= 0 for t in targets):
        raise ValueError("targets must be a non-empty list of positive bpp values")
    curves: dict[tuple, list[tuple[float, float]]] = {}
    meta: dict[tuple, str] = {}
    for r in results:
        value, rate = r.get(metric), r.get("bpp")
        if value in (None, "") or rate in (None, ""):
            continue
        key = (r["image"], r["config"])
        curves.setdefault(key, []).append((float(rate), float(value)))
        meta[key] = r.get("category", "")
    out = []
    for (image, config), points in sorted(curves.items()):
        points.sort()
        rates = np.log([p[0] for p in points])
        values = np.array([p[1] for p in points])
        for target in targets:
            x = np.log(target)
            ok = len(points) >= 2 and rates[0] <= x <= rates[-1]
            out.append({
                "image": image,
                "category": meta[(image, config)],
                "config": config,
                "target_bpp": target,
                metric: float(np.interp(x, rates, values)) if ok else None,
            })  # fmt: skip
    return out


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
    arms = [(mode, mode, config["params"]) for mode in config["modes"]]
    arms += [
        (name, spec["mode"], {**config["params"], **spec["params"]})
        for name, spec in config.get("variants", {}).items()
    ]
    results = []
    for row in rows:
        reference = _reference_text(row)
        for label, mode, params in arms:
            for quality in config["qualities"]:
                result = run_single(row["path"], mode, quality, params, row["category"], reference)
                result["config"] = label
                results.append(result)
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
