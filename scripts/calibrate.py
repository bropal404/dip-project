# OWNER: Ujjwal
"""Threshold calibration on data/calibration/ only (never data/test/).

Usage:
    uv run python -m scripts.calibrate data/calibration --out results/calibration.json
    uv run python -m scripts.calibrate --manifest data/manifest.csv --filters \
        --out results/calibration.json

With --manifest, every image of split "calibration" is used (all categories pooled).
Thresholds:
    flat_activity_max          Otsu on log1p(activity), all blocks
    edge_text_edge_density_min Otsu on edge density, blocks above the flat threshold
    coherence_min              Otsu on structure-tensor coherence of EdgeText blocks
With --filters, the post-filter parameters are grid-searched on the same images
(see calibrate_filters): the choice maximizes mean Y-PSNR of the filtered decode.
With --bilevel, the bi-level mode's lambda multiplier is grid-searched (calibrate_bilevel):
the choice minimizes the median BD-rate (Y-PSNR) vs FIXED over the calibration images.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from skimage.filters import threshold_otsu

from encoder.activity import block_orientation, compute_block_features
from encoder.blocks import pad_to_multiple
from encoder.color import rgb_to_ycbcr
from encoder.io import load_image
from lib.config import CodecConfig

_IMAGE_SUFFIXES = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
_MIN_BLOCKS = 16  # fewer blocks than this -> keep the defaults


def _refuse_test_dir(image_dir: Path) -> None:
    resolved = image_dir.resolve()
    if resolved.name == "test" and resolved.parent.name == "data":
        raise ValueError("refusing to calibrate on data/test/; use data/calibration/")


def calibration_paths(manifest: str | Path) -> list[Path]:
    """Image paths of split 'calibration' in the manifest (refuses anything else)."""
    from evaluation.experiments import read_manifest

    paths = [Path(r["path"]) for r in read_manifest(manifest, "calibration")]
    if not paths:
        raise ValueError(f"manifest {manifest} has no calibration images")
    return paths


def collect_features(image_dir: str | Path | None = None, paths: list[Path] | None = None) -> dict:
    """
    Input:  image_dir - calibration image folder, OR paths - explicit image list.
    Output: {"activity": 1-D array of all block activities, "edge_density": 1-D array,
             "coherence": 1-D array, "image": list of source image names per block}.
            Features use the default CodecConfig edge detector settings.
    """
    if paths is None:
        if image_dir is None:
            raise ValueError("give image_dir or paths")
        image_dir = Path(image_dir)
        _refuse_test_dir(image_dir)
        paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"no images found in {image_dir}")
    for path in paths:
        if "test" in Path(path).parts:
            raise ValueError(f"refusing to calibrate on a test image: {path}")
    cfg = CodecConfig()
    activity, density, coherence, names = [], [], [], []
    for path in paths:
        y = pad_to_multiple(rgb_to_ycbcr(load_image(path))[..., 0])
        a, d = compute_block_features(y, cfg)
        activity.append(a.ravel())
        density.append(d.ravel())
        coherence.append(block_orientation(y)[0].ravel())
        names.extend([Path(path).name] * a.size)
    return {
        "activity": np.concatenate(activity),
        "edge_density": np.concatenate(density),
        "coherence": np.concatenate(coherence),
        "image": names,
    }


def _otsu(values: np.ndarray) -> float | None:
    if values.size < _MIN_BLOCKS or np.ptp(values) == 0:
        return None
    return float(threshold_otsu(values))


def propose_thresholds(features: dict) -> dict:
    """
    Input:  features - from collect_features.
    Output: {"flat_activity_max": float, "edge_text_edge_density_min": float, ...}
            with the method used (e.g. Otsu on log-activity) recorded in the dict.
            flat_activity_max   = Otsu threshold on log1p(activity) over all blocks.
            edge_text_edge_density_min = Otsu threshold on edge density over non-flat blocks.
            A threshold that cannot be computed (too few / constant values) keeps the default.
    """
    defaults = CodecConfig()
    activity = np.asarray(features["activity"], dtype=np.float64)
    density = np.asarray(features["edge_density"], dtype=np.float64)
    flat_t = _otsu(np.log1p(activity))
    flat_max = float(np.expm1(flat_t)) if flat_t is not None else defaults.flat_activity_max
    busy = density[activity > flat_max]
    density_min = _otsu(busy)
    density_min = density_min if density_min is not None else defaults.edge_text_edge_density_min
    coherence = np.asarray(features.get("coherence", []), dtype=np.float64)
    coh_min = None
    if coherence.size == activity.size:
        coh_min = _otsu(coherence[(activity > flat_max) & (density >= density_min)])
    return {
        "coherence_min": coh_min if coh_min is not None else defaults.coherence_min,
        "flat_activity_max": flat_max,
        "edge_text_edge_density_min": density_min,
        "method": {
            "coherence_min": "Otsu on coherence, EdgeText blocks"
            if coh_min is not None
            else "default (insufficient data)",
            "flat_activity_max": "Otsu on log1p(activity), all blocks"
            if flat_t is not None
            else "default (insufficient data)",
            "edge_text_edge_density_min": "Otsu on edge density, blocks with activity > flat max",
        },
        "n_blocks": int(activity.size),
        "n_images": len(set(features["image"])),
    }


_DEBLOCK_GRID = [(a, b) for a in (10.0, 20.0, 40.0, 60.0, 80.0) for b in (4.0, 6.0, 8.0, 12.0)]
_BILATERAL_GRID = (10.0, 20.0, 30.0, 45.0, 60.0, 90.0)
_FILTER_QUALITIES = (20, 40, 60)


def _filter_scores(job: tuple) -> dict:
    """Mean Y-PSNR per filter setting for one image (adaptive streams, several qualities)."""
    import dataclasses

    from decoder.pipeline import decode_gu
    from encoder.pipeline import encode_image
    from evaluation.metrics import y_psnr
    from lib.config import QuantMode

    path, params = job
    rgb = load_image(path)
    scores: dict = {}
    for q in _FILTER_QUALITIES:
        cfg = CodecConfig.for_experiment(QuantMode.ADAPTIVE_NO_FILTERS, q, **params)
        data, _ = encode_image(rgb, cfg)
        scores.setdefault("none", []).append(y_psnr(rgb, decode_gu(data, cfg)[0]))
        for a, b in _DEBLOCK_GRID:
            dcfg = dataclasses.replace(cfg, deblocking=True, deblock_alpha=a, deblock_beta=b)
            scores.setdefault(f"deblock_{a}_{b}", []).append(y_psnr(rgb, decode_gu(data, dcfg)[0]))
        for sr in _BILATERAL_GRID:
            bcfg = dataclasses.replace(cfg, bilateral_texture=True, bilateral_sigma_range=sr)
            scores.setdefault(f"bilateral_{sr}", []).append(y_psnr(rgb, decode_gu(data, bcfg)[0]))
    return {k: float(np.mean(v)) for k, v in scores.items()}


def calibrate_filters(paths: list[Path], thresholds: dict) -> dict:
    """
    Input:  calibration image paths; thresholds - from propose_thresholds.
    Output: {"deblock_alpha", "deblock_beta", "bilateral_sigma_range", "scores", "method"}.
            Each filter is tuned on its own (the other off), maximizing mean Y-PSNR over
            the images and qualities 20/40/60 of ADAPTIVE streams. Score differences to
            "none" are kept so the report can state whether the filters help at all.
    """
    from concurrent.futures import ProcessPoolExecutor

    params = {k: thresholds[k] for k in ("flat_activity_max", "edge_text_edge_density_min",
                                         "coherence_min")}  # fmt: skip
    with ProcessPoolExecutor() as pool:
        per_image = list(pool.map(_filter_scores, [(p, params) for p in paths]))
    mean = {k: float(np.mean([s[k] for s in per_image])) for k in per_image[0]}
    best_deblock = max(_DEBLOCK_GRID, key=lambda ab: mean[f"deblock_{ab[0]}_{ab[1]}"])
    best_sr = max(_BILATERAL_GRID, key=lambda sr: mean[f"bilateral_{sr}"])
    return {
        "deblock_alpha": best_deblock[0],
        "deblock_beta": best_deblock[1],
        "bilateral_sigma_range": best_sr,
        "scores_mean_y_psnr": mean,
        "method": "grid search, max mean Y-PSNR on calibration images, q in (20, 40, 60)",
    }


_BILEVEL_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
_BD_QUALITIES = tuple(range(10, 100, 10))


def _bilevel_scores(job: tuple) -> dict:
    """BD-rate (Y-PSNR) of FIXED + bi-level vs FIXED, per lambda multiplier, one image."""
    from decoder.pipeline import decode_gu
    from encoder.pipeline import encode_image
    from evaluation.bdrate import bd_rate
    from evaluation.metrics import y_psnr
    from lib.config import QuantMode

    path, params = job
    rgb = load_image(path)
    pixels = rgb.shape[0] * rgb.shape[1]

    def curve(**extra) -> tuple[list, list]:
        rates, quality = [], []
        for q in _BD_QUALITIES:
            cfg = CodecConfig.for_experiment(QuantMode.FIXED, q, **params, **extra)
            data, _ = encode_image(rgb, cfg)
            rates.append(8 * len(data) / pixels)
            quality.append(y_psnr(rgb, decode_gu(data, cfg)[0]))
        return rates, quality

    ref = curve()
    return {
        str(m): bd_rate(*ref, *curve(bilevel=True, bilevel_lambda_mult=m)) for m in _BILEVEL_GRID
    }


def calibrate_bilevel(paths: list[Path], thresholds: dict) -> dict:
    """
    Input:  calibration image paths; thresholds - from propose_thresholds.
    Output: {"bilevel_lambda_mult", "bd_rate_per_image", "median_bd_rate", "method"}.
    """
    from concurrent.futures import ProcessPoolExecutor

    params = {k: thresholds[k] for k in ("flat_activity_max", "edge_text_edge_density_min")}
    with ProcessPoolExecutor() as pool:
        per_image = list(pool.map(_bilevel_scores, [(p, params) for p in paths]))
    median = {
        k: float(np.median([s[k] for s in per_image if s[k] is not None])) for k in per_image[0]
    }
    best = min(median, key=median.get)
    return {
        "bilevel_lambda_mult": float(best),
        "median_bd_rate": median,
        "bd_rate_per_image": {p.stem: s for p, s in zip(paths, per_image, strict=True)},
        "method": "grid search, min median BD-rate (Y-PSNR) of FIXED+bilevel vs FIXED, "
        f"q in {_BD_QUALITIES}",
    }


def _save_histograms(features: dict, thresholds: dict, path: Path) -> None:
    fig = Figure(figsize=(14, 4), constrained_layout=True)
    ax_a, ax_d, ax_c = fig.subplots(1, 3)
    ax_a.hist(np.log1p(features["activity"]), bins=60)
    ax_a.axvline(np.log1p(thresholds["flat_activity_max"]), color="r")
    ax_a.set_xlabel("log(1 + block activity)")
    ax_a.set_ylabel("blocks")
    ax_d.hist(features["edge_density"], bins=60)
    ax_d.axvline(thresholds["edge_text_edge_density_min"], color="r")
    ax_d.set_xlabel("edge density")
    if "coherence" in features:
        ax_c.hist(features["coherence"], bins=60)
        ax_c.axvline(thresholds["coherence_min"], color="r")
        ax_c.set_xlabel("structure-tensor coherence (all blocks)")
    fig.savefig(path, dpi=150)


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - command-line args (image dir, --out path).
    Output: exit code 0; writes thresholds JSON and feature histograms (<out stem>_hist.png).
    """
    parser = argparse.ArgumentParser(prog="calibrate", description=__doc__.splitlines()[0])
    parser.add_argument("image_dir", nargs="?")
    parser.add_argument("--manifest", help="use split 'calibration' of this manifest")
    parser.add_argument("--filters", action="store_true", help="also grid-search post-filters")
    parser.add_argument("--bilevel", action="store_true", help="also grid-search bi-level lambda")
    parser.add_argument("--out", default="results/calibration.json")
    args = parser.parse_args(argv)
    if (args.image_dir is None) == (args.manifest is None):
        parser.error("give exactly one of image_dir or --manifest")
    paths = calibration_paths(args.manifest) if args.manifest else None
    features = collect_features(args.image_dir, paths)
    thresholds = propose_thresholds(features)
    if args.filters:
        if paths is None:
            paths = sorted(
                p for p in Path(args.image_dir).iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES
            )
        thresholds["filters"] = calibrate_filters(paths, thresholds)
    if args.bilevel:
        if paths is None:
            paths = sorted(
                p for p in Path(args.image_dir).iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES
            )
        thresholds["bilevel"] = calibrate_bilevel(paths, thresholds)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(thresholds, indent=2))
    _save_histograms(features, thresholds, out.with_name(out.stem + "_hist.png"))
    print(json.dumps(thresholds, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
