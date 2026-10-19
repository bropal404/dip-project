# OWNER: Ujjwal
"""Threshold calibration on data/calibration/ only (never data/test/).

Usage: uv run python -m scripts.calibrate data/calibration --out results/calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from skimage.filters import threshold_otsu

from encoder.activity import compute_block_features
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


def collect_features(image_dir: str | Path) -> dict:
    """
    Input:  image_dir - calibration image folder.
    Output: {"activity": 1-D array of all block activities, "edge_density": 1-D array,
             "image": list of source image names per block}.
            Features use the default CodecConfig edge detector settings.
    """
    image_dir = Path(image_dir)
    _refuse_test_dir(image_dir)
    paths = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in _IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"no images found in {image_dir}")
    cfg = CodecConfig()
    activity, density, names = [], [], []
    for path in paths:
        y = rgb_to_ycbcr(load_image(path))[..., 0]
        a, d = compute_block_features(pad_to_multiple(y), cfg)
        activity.append(a.ravel())
        density.append(d.ravel())
        names.extend([path.name] * a.size)
    return {
        "activity": np.concatenate(activity),
        "edge_density": np.concatenate(density),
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
    return {
        "flat_activity_max": flat_max,
        "edge_text_edge_density_min": (
            density_min if density_min is not None else defaults.edge_text_edge_density_min
        ),
        "method": {
            "flat_activity_max": "Otsu on log1p(activity), all blocks"
            if flat_t is not None
            else "default (insufficient data)",
            "edge_text_edge_density_min": "Otsu on edge density, blocks with activity > flat max"
            if density_min is not None
            else "default (insufficient data)",
        },
        "n_blocks": int(activity.size),
        "n_images": len(set(features["image"])),
    }


def _save_histograms(features: dict, thresholds: dict, path: Path) -> None:
    fig = Figure(figsize=(10, 4), constrained_layout=True)
    ax_a, ax_d = fig.subplots(1, 2)
    ax_a.hist(np.log1p(features["activity"]), bins=60)
    ax_a.axvline(np.log1p(thresholds["flat_activity_max"]), color="r")
    ax_a.set_xlabel("log(1 + block activity)")
    ax_a.set_ylabel("blocks")
    ax_d.hist(features["edge_density"], bins=60)
    ax_d.axvline(thresholds["edge_text_edge_density_min"], color="r")
    ax_d.set_xlabel("edge density")
    fig.savefig(path, dpi=150)


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - command-line args (image dir, --out path).
    Output: exit code 0; writes thresholds JSON and feature histograms (<out stem>_hist.png).
    """
    parser = argparse.ArgumentParser(prog="calibrate", description=__doc__.splitlines()[0])
    parser.add_argument("image_dir")
    parser.add_argument("--out", default="results/calibration.json")
    args = parser.parse_args(argv)
    features = collect_features(args.image_dir)
    thresholds = propose_thresholds(features)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(thresholds, indent=2))
    _save_histograms(features, thresholds, out.with_name(out.stem + "_hist.png"))
    print(json.dumps(thresholds, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
