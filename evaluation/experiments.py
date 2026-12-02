# OWNER: Ujjwal (extended by Gopal for the extensions, agreed 2026-11-25)
"""Reproducible sweeps over image x configuration x rate point.

Experiment config (TOML or JSON), see configs/experiment.toml:

    [experiment]
    name, manifest, split
    qualities    = [...]        # quality sweep (RD curves, BD-rate)
    target_bpps  = [...]        # rate-controlled sweep (matched-bitrate tables, OCR)
    configs      = [...]        # names, each defined in [configs.<name>]
    workers      = 0            # processes; 0 = os.cpu_count()
    ocr_upscale  = 3            # bicubic upscale before Tesseract (same for every method)

    [codec]                     # CodecConfig overrides shared by every config, and used
                                # for the reference class map that region metrics use
    [configs.<name>]
    mode = "fixed" | "activity_only" | "adaptive_no_filters" | "full_pipeline" | "libjpeg"
    ...                         # CodecConfig overrides for this config only
    deblocking = true           # optional decode-time switches; override what the mode
    bilateral_texture = false   # implies (e.g. a FIXED stream decoded with deblocking)

Legacy form: [experiment] modes = [...] (one config per QuantMode value).

"libjpeg" is an EXTERNAL REFERENCE only: Pillow's libjpeg at the same IJG quality, 4:2:0,
standard Annex K tables, no optimization. Its container and entropy coder differ from .gu,
so it is plotted as a dashed reference line and never used as the baseline for claims.

Region metrics use one REFERENCE class map per image, computed from the original with the
shared [codec] parameters, so every method is scored on the same pixels.

Manifest CSV columns: path, category, split, reference (optional path to ground-truth text).
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import os
import platform
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np

from decoder.pipeline import decode_gu
from encoder.activity import compute_block_features
from encoder.blocks import pad_to_multiple
from encoder.classify import classify_blocks
from encoder.color import rgb_to_ycbcr
from encoder.io import load_image
from encoder.pipeline import encode_image
from encoder.ratecontrol import encode_to_target
from evaluation.metrics import (
    blocking_metric,
    blocking_ratio,
    bpp,
    gmsd,
    mask_psnr,
    mask_ssim,
    ms_ssim,
    psnr,
    region_psnr,
    region_ssim,
    ringing,
    side_info_fraction,
    ssim,
    y_psnr,
)
from evaluation.ocr import character_error_rate, ocr_available, ocr_text, word_error_rate
from lib.config import BlockClass, CodecConfig, QuantMode

LIBJPEG = "libjpeg"
_CLASS_SUFFIX = {BlockClass.FLAT: "flat", BlockClass.EDGE_TEXT: "edge", BlockClass.TEXTURE: "texture"}
# Ground-truth region labels of the manifest's optional "regions" mask (scripts/real_datasets.py).
# Independent of the codec's classifier: the masks come from human layout / word annotations.
GT_REGIONS = {0: "background", 1: "text", 2: "picture"}

RESULT_COLUMNS = [
    "image", "category", "split", "config", "mode", "sweep", "target_bpp", "quality",
    "total_bytes", "side_info_bytes", "bpp", "side_info_fraction",
    "psnr", "y_psnr", "ssim", "ms_ssim", "gmsd", "blocking", "blocking_ratio", "ringing",
    "psnr_flat", "psnr_edge", "psnr_texture", "ssim_flat", "ssim_edge", "ssim_texture",
    "psnr_gt_background", "psnr_gt_text", "psnr_gt_picture",
    "ssim_gt_background", "ssim_gt_text", "ssim_gt_picture",
    "bpp_side", "bpp_luma_flat", "bpp_luma_edge", "bpp_luma_texture", "bpp_chroma",
    "n_edge_directional", "bpp_bilevel", "bilevel_fraction", "cer", "wer",
    "encode_s", "decode_s",
]  # fmt: skip

_RESERVED_PARAMS = {"quality", "quant_mode", "deblocking", "bilateral_texture"}
_POST_SWITCHES = ("deblocking", "bilateral_texture")
_PACKAGES = ["numpy", "scipy", "scikit-image", "pillow", "matplotlib", "pytesseract"]
_VALID_MODES = {m.value for m in QuantMode} | {LIBJPEG}


def _check_params(params: dict, where: str) -> dict:
    field_names = {f.name for f in dataclasses.fields(CodecConfig)}
    for key in params:
        if key not in field_names:
            raise ValueError(f"{where} has unknown CodecConfig field {key!r}")
        if key in _RESERVED_PARAMS:
            raise ValueError(f"{where} must not set {key!r}; it is controlled by the sweep")
    CodecConfig(**params).validate()
    return dict(params)


def load_experiment_config(path: str | Path) -> dict:
    """
    Input:  path - TOML/JSON experiment config (see module doc).
    Output: dict with validated fields: name, manifest, split, qualities, target_bpps,
            workers, ocr_upscale, params (shared overrides), configs ({name: {"mode",
            "params"}} with shared + specific overrides merged), modes (config names).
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
    for key in ("manifest", "qualities"):
        if key not in exp:
            raise ValueError(f"[experiment] is missing {key!r}")
    qualities = exp["qualities"]
    if not (
        isinstance(qualities, list)
        and qualities
        and all(isinstance(q, int) and 1 <= q <= 100 for q in qualities)
    ):
        raise ValueError("qualities must be a non-empty list of ints in [1, 100]")
    targets = exp.get("target_bpps", [])
    if not (isinstance(targets, list) and all(isinstance(t, (int, float)) and t > 0 for t in targets)):
        raise ValueError("target_bpps must be a list of positive numbers")
    split = exp.get("split", "test")
    if split not in ("test", "calibration"):
        raise ValueError("split must be 'test' or 'calibration'")
    params = _check_params(dict(data.get("codec", {})), "[codec]")

    if "configs" in exp:
        names = exp["configs"]
        table = data.get("configs", {})
        if not (isinstance(names, list) and names):
            raise ValueError("[experiment] configs must be a non-empty list of names")
        configs = {}
        for name in names:
            spec = dict(table.get(name, {"mode": name}))
            mode = spec.pop("mode", None)
            if mode not in _VALID_MODES:
                raise ValueError(f"config {name!r}: mode must be one of {sorted(_VALID_MODES)}")
            post = {k: spec.pop(k) for k in _POST_SWITCHES if k in spec}
            if not all(isinstance(v, bool) for v in post.values()):
                raise ValueError(f"config {name!r}: deblocking / bilateral_texture must be bool")
            configs[name] = {
                "mode": mode,
                "params": {**params, **_check_params(spec, f"[configs.{name}]")},
                "post": post,
            }
    elif "modes" in exp:
        modes = exp["modes"]
        valid = {m.value for m in QuantMode}
        if not (isinstance(modes, list) and modes and all(m in valid for m in modes)):
            raise ValueError(f"modes must be a non-empty list drawn from {sorted(valid)}")
        configs = {m: {"mode": m, "params": dict(params), "post": {}} for m in modes}
    else:
        raise ValueError("[experiment] needs 'configs' (or legacy 'modes')")
    workers = exp.get("workers", 0)
    upscale = exp.get("ocr_upscale", 3)
    if not (isinstance(workers, int) and workers >= 0):
        raise ValueError("workers must be a non-negative int")
    if not (isinstance(upscale, int) and upscale >= 1):
        raise ValueError("ocr_upscale must be an int >= 1")
    return {
        "name": str(exp.get("name", path.stem)),
        "manifest": str(exp["manifest"]),
        "split": split,
        "qualities": list(qualities),
        "target_bpps": [float(t) for t in targets],
        "workers": workers,
        "ocr_upscale": upscale,
        "params": params,
        "configs": configs,
        "modes": list(configs),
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


def reference_class_map(rgb: np.ndarray, params: dict) -> np.ndarray:
    """Encoder classification of the original image with the shared parameters."""
    cfg = CodecConfig(**params)
    y = pad_to_multiple(rgb_to_ycbcr(rgb)[..., 0])
    activity, density = compute_block_features(y, cfg)
    return classify_blocks(activity, density, cfg)


def _libjpeg(rgb: np.ndarray, quality: int) -> tuple[np.ndarray, int]:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, subsampling=2, optimize=False)
    n = buf.tell()
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")), n


def load_regions(path: str | None, shape: tuple[int, int]) -> np.ndarray | None:
    """uint8 ground-truth label mask from the manifest's "regions" column (None if absent)."""
    if not path:
        return None
    from PIL import Image

    with Image.open(path) as im:
        mask = np.asarray(im)
    if mask.shape != shape:
        raise ValueError(f"region mask {path} is {mask.shape}, image is {shape}")
    unknown = set(np.unique(mask).tolist()) - set(GT_REGIONS)
    if unknown:
        raise ValueError(f"region mask {path} has unknown labels {sorted(unknown)}")
    return mask


def _quality_metrics(
    rgb: np.ndarray,
    decoded: np.ndarray,
    ref_classes: np.ndarray | None,
    regions: np.ndarray | None = None,
) -> dict:
    out = {
        "psnr": psnr(rgb, decoded),
        "y_psnr": y_psnr(rgb, decoded),
        "ssim": ssim(rgb, decoded),
        "ms_ssim": ms_ssim(rgb, decoded) if min(rgb.shape[:2]) >= 32 else None,
        "gmsd": gmsd(rgb, decoded),
        "blocking": blocking_metric(decoded),
        "blocking_ratio": blocking_ratio(decoded),
        "ringing": ringing(rgb, decoded),
    }
    for cls, suffix in _CLASS_SUFFIX.items():
        if ref_classes is None:
            out[f"psnr_{suffix}"] = out[f"ssim_{suffix}"] = None
            continue
        out[f"psnr_{suffix}"] = region_psnr(rgb, decoded, ref_classes, cls)
        out[f"ssim_{suffix}"] = region_ssim(rgb, decoded, ref_classes, cls)
    for label, name in GT_REGIONS.items():
        mask = None if regions is None else regions == label
        out[f"psnr_gt_{name}"] = None if mask is None else mask_psnr(rgb, decoded, mask)
        out[f"ssim_gt_{name}"] = None if mask is None else mask_ssim(rgb, decoded, mask)
    return out


ORIGINAL_REFERENCE = "@original"


def reference_text(row: dict, rgb: np.ndarray, upscale: int) -> str | None:
    """
    Ground-truth text of a manifest row: the contents of its `reference` file, or, when
    reference is "@original", the OCR of the uncompressed image (so CER then measures drift
    caused by compression, for real images without transcriptions). None without reference.
    """
    ref = row.get("reference")
    if not ref:
        return None
    if ref == ORIGINAL_REFERENCE:
        return ocr_text(rgb, upscale=upscale) if ocr_available() else None
    return Path(ref).read_text()


def _ocr_metrics(decoded: np.ndarray, reference_text: str | None, upscale: int) -> dict:
    if reference_text is None or not ocr_available():
        return {"cer": None, "wer": None}
    text = ocr_text(decoded, upscale=upscale) or ""
    return {
        "cer": character_error_rate(reference_text, text),
        "wer": word_error_rate(reference_text, text),
    }


def _evaluate_gu(
    rgb: np.ndarray,
    data: bytes,
    info: dict,
    cfg: CodecConfig,
    ref_classes: np.ndarray,
    encode_s: float,
    regions: np.ndarray | None = None,
) -> dict:
    height, width = rgb.shape[:2]
    pixels = height * width
    t0 = time.perf_counter()
    decoded, _ = decode_gu(data, cfg)
    decode_s = time.perf_counter() - t0
    block_bits = info["luma_block_bits"]
    luma_bits = 8 * (info["luma_payload_bytes"] - 4)
    row = {
        "total_bytes": info["total_bytes"],
        "side_info_bytes": info["side_info_bytes"],
        "bpp": bpp(info["total_bytes"], height, width),
        "side_info_fraction": side_info_fraction(info["side_info_bytes"], info["total_bytes"]),
        "bpp_side": 8 * info["side_info_bytes"] / pixels,
        "bpp_chroma": 8 * (info["payload_bytes"] - info["luma_payload_bytes"]) / pixels,
        "n_edge_directional": int(np.count_nonzero(info["direction_map"])),
        "bpp_bilevel": 8 * info.get("bilevel_bytes", 0) / pixels,
        "bilevel_fraction": float(np.mean(info["bilevel_map"])) if "bilevel_map" in info else 0.0,
        "encode_s": encode_s,
        "decode_s": decode_s,
    }
    for cls, suffix in _CLASS_SUFFIX.items():
        # luma bits of a class = its DCT bits + its bi-level bits (0 without the mode)
        bits = float(block_bits[ref_classes == cls].sum())
        if "bilevel_block_bits" in info:
            bits += float(info["bilevel_block_bits"][ref_classes == cls].sum())
        row[f"bpp_luma_{suffix}"] = bits / pixels
    # block bits exclude the final padding of the luma payload (< 8 bits)
    assert int(block_bits.sum()) <= luma_bits < int(block_bits.sum()) + 8
    row.update(_quality_metrics(rgb, decoded, ref_classes, regions))
    return row, decoded


def evaluate_image_config(job: dict) -> list[dict]:
    """
    Input:  job - {"row": manifest row, "name": config name, "spec": {"mode", "params"},
                   "shared": shared params, "qualities", "target_bpps", "ocr_upscale"}.
    Output: result rows (RESULT_COLUMNS) for the quality sweep and the target sweep.
            OCR runs on the target sweep only (matched bitrate). Unreachable targets
            (below the rate at quality 1) are skipped.
    """
    row, name, spec = job["row"], job["name"], job["spec"]
    rgb = load_image(row["path"])
    reference = reference_text(row, rgb, job["ocr_upscale"])
    ref_classes = reference_class_map(rgb, job["shared"])
    regions = load_regions(row.get("regions"), rgb.shape[:2])
    base = {
        "image": row["path"],
        "category": row["category"],
        "split": row["split"],
        "config": name,
        "mode": spec["mode"],
    }
    results = []
    if spec["mode"] == LIBJPEG:
        for q in job["qualities"]:
            t0 = time.perf_counter()
            decoded, n = _libjpeg(rgb, q)
            elapsed = time.perf_counter() - t0
            out = {**base, "sweep": "quality", "target_bpp": None, "quality": q}
            out.update(
                total_bytes=n,
                side_info_bytes=0,
                bpp=bpp(n, *rgb.shape[:2]),
                side_info_fraction=0.0,
                encode_s=elapsed,
            )
            out.update(_quality_metrics(rgb, decoded, ref_classes, regions))
            results.append(out)
        return results

    mode = QuantMode(spec["mode"])
    post = spec.get("post", {})
    cache: dict[int, tuple[bytes, dict]] = {}
    times: dict[int, float] = {}
    for q in job["qualities"]:
        cfg = dataclasses.replace(CodecConfig.for_experiment(mode, q, **spec["params"]), **post)
        t0 = time.perf_counter()
        cache[q] = encode_image(rgb, cfg)
        times[q] = time.perf_counter() - t0
        metrics, _ = _evaluate_gu(rgb, *cache[q], cfg, ref_classes, times[q], regions)
        results.append({**base, "sweep": "quality", "target_bpp": None, "quality": q, **metrics})
    for target in job["target_bpps"]:
        cfg = dataclasses.replace(CodecConfig.for_experiment(mode, 50, **spec["params"]), **post)
        t0 = time.perf_counter()
        try:
            rc = encode_to_target(rgb, cfg, target, cache)
        except ValueError:
            continue
        cfg = dataclasses.replace(cfg, quality=rc.quality)
        metrics, decoded = _evaluate_gu(
            rgb, rc.data, rc.info, cfg, ref_classes, time.perf_counter() - t0, regions
        )
        metrics.update(_ocr_metrics(decoded, reference, job["ocr_upscale"]))
        results.append(
            {**base, "sweep": "target", "target_bpp": target, "quality": rc.quality, **metrics}
        )
    return results


def run_single(
    image_path: str | Path,
    config_name: str,
    quality: int,
    params: dict,
    category: str = "",
    reference_text: str | None = None,
) -> dict:
    """
    Input:  image_path; config_name - a QuantMode value; quality; params - codec parameters.
            category / reference_text are optional extras (manifest category; ground-truth
            text for OCR on text-bearing images).
    Output: one result row (RESULT_COLUMNS) for this single quality setting.
    """
    rgb = load_image(image_path)
    cfg = CodecConfig.for_experiment(QuantMode(config_name), quality, **params)
    t0 = time.perf_counter()
    data, info = encode_image(rgb, cfg)
    elapsed = time.perf_counter() - t0
    metrics, decoded = _evaluate_gu(
        rgb, data, info, cfg, reference_class_map(rgb, params), elapsed
    )
    metrics.update(_ocr_metrics(decoded, reference_text, 1))
    return {
        "image": str(image_path),
        "category": category,
        "split": "",
        "config": config_name,
        "mode": config_name,
        "sweep": "quality",
        "target_bpp": None,
        "quality": quality,
        **metrics,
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
    try:
        import pytesseract

        out["tesseract"] = str(pytesseract.get_tesseract_version())
    except Exception:  # optional: pytesseract or the binary may be missing
        out["tesseract"] = None
    return out


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> Path:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k: ("" if r.get(k) is None else r[k]) for k in columns} for r in rows)
    return path


def run_sweep(config: dict, out_dir: str | Path) -> Path:
    """
    Input:  config - from load_experiment_config; out_dir - results directory.
    Output: path to results CSV (out_dir/results.csv). Also writes
            out_dir/manifest.json (config, image list with SHA-256, package versions,
            UTC timestamp) and out_dir/originals.csv (OCR of the uncompressed images).
    """
    rows = read_manifest(config["manifest"], config["split"])
    if not rows:
        raise ValueError(
            f"manifest {config['manifest']} has no images in split {config['split']!r}"
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = config.get("configs") or {
        m: {"mode": m, "params": config["params"]} for m in config["modes"]
    }
    jobs = [
        {
            "row": row,
            "name": name,
            "spec": spec,
            "shared": config["params"],
            "qualities": config["qualities"],
            "target_bpps": config.get("target_bpps", []),
            "ocr_upscale": config.get("ocr_upscale", 3),
        }
        for row in rows
        for name, spec in configs.items()
    ]
    workers = config.get("workers", 0) or os.cpu_count() or 1
    # Tesseract is multithreaded (OpenMP); one thread per worker avoids oversubscription.
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    if workers == 1 or len(jobs) == 1:
        chunks = [evaluate_image_config(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            chunks = list(pool.map(evaluate_image_config, jobs))
    results = [r for chunk in chunks for r in chunk]
    csv_path = _write_csv(out_dir / "results.csv", results, RESULT_COLUMNS)

    originals = []
    for row in rows:
        # originals are scored only against real ground truth (OCR of itself is CER 0)
        if row.get("reference") and row["reference"] != ORIGINAL_REFERENCE and ocr_available():
            rgb = load_image(row["path"])
            originals.append(
                {"image": row["path"], "category": row["category"],
                 **_ocr_metrics(rgb, Path(row["reference"]).read_text(),
                                config.get("ocr_upscale", 3))}
            )  # fmt: skip
    _write_csv(out_dir / "originals.csv", originals, ["image", "category", "cer", "wer"])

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
