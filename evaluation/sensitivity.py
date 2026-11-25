# OWNER: Gopal
"""Threshold sensitivity (D8) and classification stability (calibration vs test).

Sensitivity: each calibrated threshold is multiplied by a factor (one at a time, others
fixed) and the per-image BD-rate (Y-PSNR) of the test configuration against the FIXED
baseline is recomputed. The FIXED curve does not depend on the thresholds, so it is
computed once per image. Reported separately for the calibration and test splits; only the
calibration split may inform parameter choices.

Stability: block class proportions (and EdgeText direction proportions) per image, with the
calibrated thresholds, so calibration and test distributions can be compared.
"""

from __future__ import annotations

import dataclasses
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from decoder.pipeline import decode_gu
from encoder.activity import block_orientation, compute_block_features
from encoder.blocks import pad_to_multiple
from encoder.classify import classify_blocks, classify_directions
from encoder.color import rgb_to_ycbcr
from encoder.io import load_image
from encoder.pipeline import encode_image
from evaluation.bdrate import bd_rate, summarize
from evaluation.metrics import bpp, y_psnr
from lib.config import BlockClass, CodecConfig, EdgeDirection, QuantMode

DEFAULT_FACTORS = (0.5, 0.75, 1.0, 1.25, 1.5)
DEFAULT_PARAMS = ("flat_activity_max", "edge_text_edge_density_min", "coherence_min")
_BOUNDED = {"edge_text_edge_density_min": 1.0, "coherence_min": 1.0}


def _curve(rgb: np.ndarray, mode: QuantMode, params: dict, qualities) -> tuple[list, list]:
    rates, quality = [], []
    for q in qualities:
        cfg = CodecConfig.for_experiment(mode, q, **params)
        data, _ = encode_image(rgb, cfg)
        decoded, _ = decode_gu(data, cfg)
        rates.append(bpp(len(data), *rgb.shape[:2]))
        quality.append(y_psnr(rgb, decoded))
    return rates, quality


def _image_job(job: dict) -> list[dict]:
    row = job["row"]
    rgb = load_image(row["path"])
    ref = _curve(rgb, QuantMode.FIXED, job["shared"], job["qualities"])
    mode = QuantMode(job["mode"])
    out = []
    for param in job["param_names"]:
        for factor in job["factors"]:
            params = dict(job["params"])
            value = params.get(param, getattr(CodecConfig(), param)) * factor
            params[param] = min(value, _BOUNDED.get(param, value))
            test = _curve(rgb, mode, params, job["qualities"])
            out.append(
                {
                    "param": param,
                    "factor": factor,
                    "value": params[param],
                    "image": row["path"],
                    "category": row["category"],
                    "split": row["split"],
                    "bd_rate": bd_rate(ref[0], ref[1], test[0], test[1]),
                }
            )
    return out


def run_sensitivity(
    rows: list[dict],
    shared: dict,
    mode: str,
    params: dict,
    qualities: list[int],
    factors=DEFAULT_FACTORS,
    param_names=DEFAULT_PARAMS,
    workers: int = 0,
) -> list[dict]:
    """
    Input:  rows - manifest rows (any split); shared - params for the FIXED baseline;
            mode / params - the configuration under test; qualities - RD points (>= 4);
            factors, param_names - the grid.
    Output: one row per (param, factor, image): param, factor, value, image, category,
            split, bd_rate (Y-PSNR BD-rate % vs FIXED).
    """
    if len(qualities) < 4:
        raise ValueError("need at least 4 qualities for BD-rate")
    jobs = [
        {
            "row": r,
            "shared": shared,
            "mode": mode,
            "params": params,
            "qualities": list(qualities),
            "factors": list(factors),
            "param_names": list(param_names),
        }
        for r in rows
    ]
    workers = workers or os.cpu_count() or 1
    if workers == 1:
        chunks = [_image_job(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            chunks = list(pool.map(_image_job, jobs))
    return [r for chunk in chunks for r in chunk]


def summarize_sensitivity(rows: list[dict]) -> list[dict]:
    """Median BD-rate (and CI) per (split, category, param, factor)."""
    groups: dict = defaultdict(list)
    for r in rows:
        groups[r["split"], r["category"], r["param"], r["factor"]].append(r["bd_rate"])
    out = []
    for (split, cat, param, factor), values in sorted(groups.items()):
        s = summarize(values)
        out.append(
            {
                "split": split,
                "category": cat,
                "param": param,
                "factor": factor,
                "n": s["n"],
                "bd_rate_median": s["median"],
                "ci_low": s["ci_low"],
                "ci_high": s["ci_high"],
            }
        )
    return out


def class_statistics(rows: list[dict], params: dict) -> list[dict]:
    """
    Output: one row per image: image, category, split, frac_flat, frac_edge, frac_texture,
            frac_dir_horizontal / frac_dir_vertical (share of EdgeText blocks),
            mean_log_activity, mean_edge_density.
    """
    cfg = dataclasses.replace(CodecConfig(**params))
    out = []
    for r in rows:
        y = pad_to_multiple(rgb_to_ycbcr(load_image(r["path"]))[..., 0])
        activity, density = compute_block_features(y, cfg)
        classes = classify_blocks(activity, density, cfg)
        directions = classify_directions(classes, *block_orientation(y), cfg)
        n_edge = max(int(np.sum(classes == BlockClass.EDGE_TEXT)), 1)
        out.append(
            {
                "image": r["path"],
                "category": r["category"],
                "split": r["split"],
                "frac_flat": float(np.mean(classes == BlockClass.FLAT)),
                "frac_edge": float(np.mean(classes == BlockClass.EDGE_TEXT)),
                "frac_texture": float(np.mean(classes == BlockClass.TEXTURE)),
                "frac_dir_horizontal": float(np.sum(directions == EdgeDirection.HORIZONTAL) / n_edge),
                "frac_dir_vertical": float(np.sum(directions == EdgeDirection.VERTICAL) / n_edge),
                "mean_log_activity": float(np.mean(np.log1p(activity))),
                "mean_edge_density": float(np.mean(density)),
            }
        )
    return out


def summarize_classes(rows: list[dict]) -> list[dict]:
    """Mean and std of each class fraction per (category, split)."""
    keys = ["frac_flat", "frac_edge", "frac_texture", "frac_dir_horizontal", "frac_dir_vertical"]
    groups: dict = defaultdict(list)
    for r in rows:
        groups[r["category"], r["split"]].append(r)
    out = []
    for (cat, split), rs in sorted(groups.items()):
        row = {"category": cat, "split": split, "n": len(rs)}
        for k in keys:
            values = np.array([r[k] for r in rs])
            row[f"{k}_mean"] = float(values.mean())
            row[f"{k}_std"] = float(values.std())
        out.append(row)
    return out
