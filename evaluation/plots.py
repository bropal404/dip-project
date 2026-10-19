# OWNER: Ujjwal
"""Rate-distortion curves, class-map visualizations, representative crops.

Figures are built with matplotlib's object-oriented API (no pyplot), so no display or global
backend is needed.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from lib.config import BLOCK_SIZE, BlockClass

_METRICS = {"psnr": "PSNR (dB)", "ssim": "SSIM"}
_CLASS_COLORS = {
    BlockClass.FLAT: (0.2, 0.4, 1.0),
    BlockClass.EDGE_TEXT: (1.0, 0.2, 0.2),
    BlockClass.TEXTURE: (0.1, 0.8, 0.2),
}


def _save(fig: Figure, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return out_path


def plot_rd_curves(results_csv: str | Path, metric: str, out_path: str | Path) -> Path:
    """
    Input:  results_csv - from evaluation.experiments.run_sweep;
            metric - "psnr" | "ssim"; out_path - PNG path.
    Output: path of a figure with metric vs bpp, one line per config, one panel per category.
            Points are averaged over the images of a category at each quality.
    """
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {sorted(_METRICS)}, got {metric!r}")
    # category -> config -> quality -> list of (bpp, metric)
    groups: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(results_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            if row[metric] in ("", None):
                continue
            groups[row["category"] or "all"][row["config"]][int(row["quality"])].append(
                (float(row["bpp"]), float(row[metric]))
            )
    if not groups:
        raise ValueError(f"no usable rows for metric {metric!r} in {results_csv}")
    categories = sorted(groups)
    fig = Figure(figsize=(5 * len(categories), 4), constrained_layout=True)
    for ax, category in zip(
        fig.subplots(1, len(categories), squeeze=False)[0], categories, strict=True
    ):
        for config in sorted(groups[category]):
            points = [
                tuple(np.mean(v, axis=0)) for _, v in sorted(groups[category][config].items())
            ]
            points.sort()
            ax.plot(*zip(*points, strict=True), marker="o", label=config)
        ax.set_title(category)
        ax.set_xlabel("bits per pixel")
        ax.set_ylabel(_METRICS[metric])
        ax.grid(alpha=0.3)
        ax.legend()
    return _save(fig, out_path)


def plot_class_map(rgb: np.ndarray, class_map: np.ndarray, out_path: str | Path) -> Path:
    """
    Input:  rgb - uint8 (H, W, 3); class_map - uint8 (nby, nbx); out_path - PNG path.
    Output: path of a figure: image with a semi-transparent colour overlay per 8x8 block
            (Flat / EdgeText / Texture) and a legend.
    """
    rgb = np.asarray(rgb)
    class_map = np.asarray(class_map)
    height, width = rgb.shape[:2]
    if (
        class_map.ndim != 2
        or class_map.shape[0] * BLOCK_SIZE < height
        or (class_map.shape[1] * BLOCK_SIZE < width)
    ):
        raise ValueError(f"class map {class_map.shape} does not cover image {rgb.shape[:2]}")
    colors = np.array([_CLASS_COLORS[c] for c in BlockClass])
    overlay = np.repeat(np.repeat(colors[class_map], BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1)
    overlay = overlay[:height, :width]
    fig = Figure(figsize=(8, 8 * height / max(width, 1) + 0.5), constrained_layout=True)
    ax = fig.subplots()
    ax.imshow(rgb, interpolation="nearest")
    ax.imshow(overlay, alpha=0.4, interpolation="nearest")
    ax.set_axis_off()
    ax.legend(
        handles=[Patch(color=_CLASS_COLORS[c], alpha=0.6, label=c.name) for c in BlockClass],
        loc="lower right",
    )
    return _save(fig, out_path)


def save_crops(
    images: dict[str, np.ndarray], box: tuple[int, int, int, int], out_path: str | Path
) -> Path:
    """
    Input:  images - {label: uint8 (H, W, 3)} e.g. original and each config's reconstruction;
            box - (top, left, height, width) crop region; out_path - PNG path.
    Output: path of a side-by-side crop comparison figure (nearest-neighbour zoom).
    """
    if not images:
        raise ValueError("images is empty")
    top, left, h, w = box
    if min(top, left) < 0 or h <= 0 or w <= 0:
        raise ValueError(f"invalid crop box {box}")
    fig = Figure(figsize=(3.5 * len(images), 3.5 * h / w + 0.4), constrained_layout=True)
    axes = fig.subplots(1, len(images), squeeze=False)[0]
    for ax, (label, img) in zip(axes, images.items(), strict=True):
        if top + h > img.shape[0] or left + w > img.shape[1]:
            raise ValueError(f"crop box {box} is outside image {label!r} {img.shape[:2]}")
        ax.imshow(img[top : top + h, left : left + w], interpolation="nearest")
        ax.set_title(label)
        ax.set_axis_off()
    return _save(fig, out_path)
