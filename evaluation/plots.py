# OWNER: Ujjwal
"""Rate-distortion curves, class-map visualizations, representative crops."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def plot_rd_curves(results_csv: str | Path, metric: str, out_path: str | Path) -> Path:
    """
    Input:  results_csv - from evaluation.experiments.run_sweep;
            metric - "psnr" | "ssim"; out_path - PNG path.
    Output: path of a figure with metric vs bpp, one line per config, one panel per category.
    """
    raise NotImplementedError


def plot_class_map(rgb: np.ndarray, class_map: np.ndarray, out_path: str | Path) -> Path:
    """
    Input:  rgb - uint8 (H, W, 3); class_map - uint8 (nby, nbx); out_path - PNG path.
    Output: path of a figure: image with a semi-transparent colour overlay per 8x8 block
            (Flat / EdgeText / Texture) and a legend.
    """
    raise NotImplementedError


def save_crops(
    images: dict[str, np.ndarray], box: tuple[int, int, int, int], out_path: str | Path
) -> Path:
    """
    Input:  images - {label: uint8 (H, W, 3)} e.g. original and each config's reconstruction;
            box - (top, left, height, width) crop region; out_path - PNG path.
    Output: path of a side-by-side crop comparison figure (nearest-neighbour zoom).
    """
    raise NotImplementedError
