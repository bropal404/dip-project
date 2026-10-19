# OWNER: Ujjwal
"""Reproduce all reported results from one config file.

Usage: uv run python -m scripts.run_experiments configs/experiment.toml --out results/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from decoder.pipeline import decode_gu
from encoder.io import load_image
from encoder.pipeline import encode_image
from evaluation import experiments, plots
from lib.config import CodecConfig, QuantMode

_CROP_SIZE = 64


def _qualitative_figures(config: dict, out_dir: Path) -> None:
    """Class map and per-mode crop comparison for the first image of each category."""
    quality = sorted(config["qualities"])[len(config["qualities"]) // 2]
    seen: set[str] = set()
    for row in experiments.read_manifest(config["manifest"], config["split"]):
        category = row["category"] or "all"
        if category in seen:
            continue
        seen.add(category)
        stem = Path(row["path"]).stem
        rgb = load_image(row["path"])
        images = {"original": rgb}
        for mode in config["modes"]:
            cfg = CodecConfig.for_experiment(QuantMode(mode), quality, **config["params"])
            data, info = encode_image(rgb, cfg)
            images[mode] = decode_gu(data, cfg)[0]
            if mode == QuantMode.ADAPTIVE_NO_FILTERS.value:
                plots.plot_class_map(
                    rgb, info["class_map"], out_dir / f"classmap_{category}_{stem}.png"
                )
        h, w = rgb.shape[:2]
        size = min(_CROP_SIZE, h, w)
        box = ((h - size) // 2, (w - size) // 2, size, size)
        plots.save_crops(images, box, out_dir / f"crops_{category}_{stem}_q{quality}.png")


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - config path and --out directory.
    Output: exit code 0; runs evaluation.experiments.run_sweep then evaluation.plots
            (RD curves, class maps, crops) into the output directory.
    """
    parser = argparse.ArgumentParser(prog="run_experiments", description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    config = experiments.load_experiment_config(args.config)
    out_dir = Path(args.out)
    csv_path = experiments.run_sweep(config, out_dir)
    plots.plot_rd_curves(csv_path, "psnr", out_dir / "rd_psnr.png")
    plots.plot_rd_curves(csv_path, "ssim", out_dir / "rd_ssim.png")
    _qualitative_figures(config, out_dir)
    print(f"results written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
