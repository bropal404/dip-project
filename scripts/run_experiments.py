# OWNER: Ujjwal (extended by Gopal for the extensions, agreed 2026-11-25)
"""Reproduce all reported results from one config file.

Usage:
    uv run python -m scripts.run_experiments configs/experiment.toml --out results/
    uv run python -m scripts.run_experiments configs/experiment.toml --out results/ \\
        --skip-sweep          # reuse results/results.csv, redo tables and figures

Outputs (all under --out):
    results.csv, originals.csv, manifest.json      raw measurements + provenance
    tables/*.csv, tables/*.md                       BD statistics, matched-bitrate, ...
    figures/*.png                                   RD curves, allocation, legibility, ...
    qualitative/*.png                               class/direction maps, crops
    sensitivity.csv, class_stats.csv                threshold sensitivity, class stability
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from decoder.pipeline import decode_gu
from encoder.io import load_image
from encoder.ratecontrol import encode_to_target
from evaluation import analysis, experiments, plots, sensitivity
from lib.config import BlockClass, CodecConfig, QuantMode

PROPOSAL_CONFIGS = ["fixed", "activity_only", "tm5", "literal", "adaptive_no_filters",
                    "full_pipeline", "libjpeg"]  # fmt: skip
EXTENSION_CONFIGS = ["fixed", "adaptive_no_filters", "full_pipeline", "adaptive_ctx",
                     "adaptive_ctx_dir", "adaptive_ctx_dir_filters"]  # fmt: skip
DIAGNOSTIC_CONFIGS = ["fixed", "fixed_deblock", "literal", "literal_ctx", "adaptive_no_filters",
                      "adaptive_ctx", "full_pipeline"]  # fmt: skip
BILEVEL_CONFIGS = ["fixed", "fixed_bilevel", "fixed_bilevel_all", "adaptive_ctx",
                   "adaptive_ctx_bilevel", "libjpeg"]  # fmt: skip
BD_METRICS = ["y_psnr", "ssim", "ms_ssim", "gmsd", "psnr_edge"]
MATCHED_METRICS = ["y_psnr", "ssim", "ms_ssim", "gmsd", "psnr_flat", "psnr_edge",
                   "psnr_texture", "blocking_ratio", "ringing", "side_info_fraction",
                   "cer", "wer"]  # fmt: skip
_CROP = 64
# Qualitative examples per category: (file-name stem, target bpp). Chosen for content
# (photo with texture and edges; text size near the legibility threshold), not results.
QUALITATIVE = {"photo": ("kodim14", 0.5), "text_synthetic": ("text_white_10px", 1.5)}


def _present(configs: list[str], available: set[str]) -> list[str]:
    return [c for c in configs if c in available]


def make_tables_and_figures(config: dict, out: Path) -> None:
    rows = analysis.load_results(out / "results.csv")
    available = {r["config"] for r in rows}
    tables, figures = out / "tables", out / "figures"
    names = list(config["configs"])

    analysis.write_table(
        analysis.bd_summary(rows, "fixed", [c for c in names if c != "libjpeg"], BD_METRICS),
        tables / "bd_vs_fixed",
        "Per-image BD-rate vs fixed (quality sweep): median, bootstrap 95% CI, wins, Wilcoxon p",
    )
    analysis.write_table(
        analysis.bd_summary(rows, "fixed", [c for c in names if c not in ("libjpeg", "fixed")],
                            ["y_psnr", "psnr_edge"], rate_key="bpp_no_side"),
        tables / "bd_vs_fixed_no_side_info",
        "Oracle diagnostic: BD-rate vs fixed with side-info bits removed from the rate",
    )  # fmt: skip
    analysis.write_table(
        analysis.bd_summary(rows, "adaptive_no_filters",
                            _present(["adaptive_ctx", "adaptive_ctx_dir"], available),
                            ["y_psnr", "psnr_edge"]),
        tables / "bd_extensions_vs_adaptive",
        "Extensions vs plain adaptive: per-image BD-rate",
    )  # fmt: skip
    if {"fixed_444", "adaptive_444"} <= available:  # 4:4:4 ablation (no chroma subsampling)
        analysis.write_table(
            analysis.bd_summary(rows, "fixed_444", ["adaptive_444"], BD_METRICS),
            tables / "bd_444",
            "4:4:4 ablation: adaptive vs fixed, both without chroma subsampling",
        )
    matched = analysis.matched_table(rows, MATCHED_METRICS)
    analysis.write_table(matched, tables / "matched_bitrate", "Means at matched bitrate")
    legible = analysis.legibility(rows)
    originals = analysis.originals_legibility(out / "originals.csv")
    analysis.write_table(legible, tables / "legibility", "Smallest legible font (CER <= 10%)")
    analysis.write_table(originals, tables / "legibility_originals", "Uncompressed originals")
    alloc = analysis.bit_allocation(rows)
    analysis.write_table(alloc, tables / "bit_allocation", "Bits per reference class")
    overhead = analysis.overhead_table(rows)
    analysis.write_table(overhead, tables / "overhead", "Side-info overhead (quality sweep)")
    for off, on in (("adaptive_no_filters", "full_pipeline"),
                    ("adaptive_ctx_dir", "adaptive_ctx_dir_filters"),
                    ("fixed", "fixed_deblock")):  # fmt: skip
        if off in available and on in available:
            effect = analysis.filter_effect(rows, off, on)
            analysis.write_table(effect, tables / f"filters_{on}", f"Post-filters: {off} vs {on}")
            if on == "full_pipeline":
                plots.plot_filter_effect(effect, figures / "filter_effect.png")

    csv_path = out / "results.csv"
    for metric in ("y_psnr", "ssim", "ms_ssim", "gmsd", "psnr_edge"):
        plots.plot_rd_curves(csv_path, metric, figures / f"rd_{metric}_proposal.png",
                             _present(PROPOSAL_CONFIGS, available))  # fmt: skip
        plots.plot_rd_curves(csv_path, metric, figures / f"rd_{metric}_extensions.png",
                             _present(EXTENSION_CONFIGS, available))  # fmt: skip
        plots.plot_rd_curves(csv_path, metric, figures / f"rd_{metric}_diagnostics.png",
                             _present(DIAGNOSTIC_CONFIGS, available))  # fmt: skip
    for target in config["target_bpps"]:
        tag = f"{target:g}".replace(".", "p")
        try:
            plots.plot_bit_allocation(alloc, target, figures / f"bit_allocation_{tag}.png")
            plots.plot_region_quality(alloc, target, figures / f"region_quality_{tag}.png")
        except ValueError:
            pass
    if legible:
        plots.plot_legibility(legible, originals, figures / "legibility_proposal.png",
                              _present(PROPOSAL_CONFIGS, available))  # fmt: skip
        plots.plot_legibility(legible, originals, figures / "legibility_extensions.png",
                              _present(EXTENSION_CONFIGS, available))  # fmt: skip
    plots.plot_overhead(overhead, figures / "side_info_overhead.png",
                        _present(["activity_only", "adaptive_no_filters", "adaptive_ctx",
                                  "adaptive_ctx_dir"], available))  # fmt: skip
    make_bilevel_tables_and_figures(config, rows, out)
    params = config["params"]
    plots.plot_dct_masks(params.get("edge_cutoff", CodecConfig().edge_cutoff),
                         params.get("direction_band", CodecConfig().direction_band),
                         figures / "dct_directional_masks.png")  # fmt: skip


def make_bilevel_tables_and_figures(config: dict, rows: list[dict], out: Path) -> None:
    """Tables and figures of the bi-level extension (skipped if it was not swept)."""
    available = {r["config"] for r in rows}
    if "fixed_bilevel" not in available:
        return
    tables, figures = out / "tables", out / "figures"
    panel = _present(BILEVEL_CONFIGS, available)
    tested = [c for c in panel if c not in ("fixed", "libjpeg", "adaptive_ctx")]
    analysis.write_table(
        analysis.bd_summary(rows, "fixed", tested + ["adaptive_ctx"], BD_METRICS),
        tables / "bd_bilevel_vs_fixed",
        "Bi-level extension: per-image BD-rate vs fixed",
    )
    if "adaptive_ctx_bilevel" in available:
        analysis.write_table(
            analysis.bd_summary(rows, "adaptive_ctx", ["adaptive_ctx_bilevel"], BD_METRICS),
            tables / "bd_bilevel_vs_adaptive_ctx",
            "Bi-level mode added to the adaptive pipeline: BD-rate vs adaptive_ctx",
        )
    if "fixed_bilevel_all" in available:
        analysis.write_table(
            analysis.bd_summary(rows, "fixed_bilevel", ["fixed_bilevel_all"], BD_METRICS),
            tables / "bd_bilevel_gate",
            "Class gate ablation: every block may switch vs EdgeText only",
        )
    analysis.write_table(analysis.bilevel_usage(rows), tables / "bilevel_usage",
                         "Share of blocks coded bi-level")  # fmt: skip
    csv_path = out / "results.csv"
    for metric in ("y_psnr", "ms_ssim", "gmsd", "psnr_edge", "ringing"):
        plots.plot_rd_curves(csv_path, metric, figures / f"rd_{metric}_bilevel.png", panel)
    alloc = analysis.bit_allocation(rows)
    for target in config["target_bpps"]:
        tag = f"{target:g}".replace(".", "p")
        try:
            plots.plot_region_quality(alloc, target, figures / f"region_quality_bilevel_{tag}.png",
                                      [c for c in panel if c != "libjpeg"])  # fmt: skip
        except ValueError:
            pass
    legible = analysis.legibility(rows)
    if legible:
        originals = analysis.originals_legibility(out / "originals.csv")
        plots.plot_legibility(legible, originals, figures / "legibility_bilevel.png", panel)


def run_stability_and_sensitivity(config: dict, out: Path, qualities: list[int]) -> None:
    all_rows = experiments.read_manifest(config["manifest"])
    stats = sensitivity.class_statistics(all_rows, config["params"])
    analysis.write_table(stats, out / "class_stats", "Class shares per image")
    summary = sensitivity.summarize_classes(stats)
    analysis.write_table(summary, out / "tables" / "class_stability", "Class shares, cal vs test")
    plots.plot_class_stability(summary, out / "figures" / "class_stability.png")

    spec = config["configs"].get("adaptive_ctx_dir") or config["configs"]["adaptive_no_filters"]
    rows = sensitivity.run_sensitivity(
        all_rows, config["params"], spec["mode"], spec["params"], qualities,
        workers=config.get("workers", 0),
    )  # fmt: skip
    analysis.write_table(rows, out / "sensitivity", "Threshold sensitivity, per image")
    summary = sensitivity.summarize_sensitivity(rows)
    analysis.write_table(summary, out / "tables" / "sensitivity", "Threshold sensitivity")
    plots.plot_sensitivity(summary, out / "figures" / "sensitivity.png")


def _best_box(ref_classes: np.ndarray, cls: int, shape: tuple[int, int]) -> tuple | None:
    """64x64 crop (block-aligned) with the largest share of class cls, or None."""
    k = _CROP // 8
    mask = (ref_classes == cls).astype(float)
    if mask.shape[0] < k or mask.shape[1] < k:
        return None
    best, best_box = 0.0, None
    for by in range(mask.shape[0] - k + 1):
        for bx in range(mask.shape[1] - k + 1):
            share = mask[by : by + k, bx : bx + k].mean()
            if share > best and (by + k) * 8 <= shape[0] and (bx + k) * 8 <= shape[1]:
                best, best_box = share, (by * 8, bx * 8, _CROP, _CROP)
    return best_box if best >= 0.5 else None


def make_bilevel_qualitative(config: dict, out: Path) -> None:
    """Bi-level block maps and crops (fixed vs fixed + bi-level) at the QUALITATIVE targets."""
    names = _present(["fixed", "fixed_bilevel", "adaptive_ctx", "adaptive_ctx_bilevel"],
                     set(config["configs"]))  # fmt: skip
    if "fixed_bilevel" not in names:
        return
    qual = out / "qualitative"
    for row in experiments.read_manifest(config["manifest"], config["split"]):
        category = row["category"] or "all"
        stem = Path(row["path"]).stem
        if QUALITATIVE.get(category, ("",))[0] != stem:
            continue
        target = QUALITATIVE[category][1]
        rgb = load_image(row["path"])
        ref_classes = experiments.reference_class_map(rgb, config["params"])
        images = {"original": rgb}
        for name in names:
            spec = config["configs"][name]
            cfg = CodecConfig.for_experiment(QuantMode(spec["mode"]), 50, **spec["params"])
            try:
                rc = encode_to_target(rgb, cfg, target)
            except ValueError:
                continue
            cfg = CodecConfig.for_experiment(QuantMode(spec["mode"]), rc.quality, **spec["params"])
            images[f"{plots.config_label(name)}\n{rc.bpp:.3f} bpp, q{rc.quality}"] = decode_gu(
                rc.data, cfg
            )[0]
            if name == "fixed_bilevel":
                plots.plot_bilevel_map(rgb, rc.info["bilevel_map"],
                                       qual / f"bilevel_map_{category}_{stem}.png")  # fmt: skip
        tag = f"{target:g}".replace(".", "p")
        box = _best_box(ref_classes, BlockClass.EDGE_TEXT, rgb.shape[:2])
        if box is not None:
            plots.save_crops(images, box, qual / f"crops_bilevel_{category}_{stem}_{tag}bpp.png")


def make_qualitative(config: dict, out: Path, default_target: float) -> None:
    """Class/direction maps and class-region crops at a matched bitrate, per category."""
    qual = out / "qualitative"
    rows = experiments.read_manifest(config["manifest"], config["split"])
    chosen: dict[str, tuple[dict, float]] = {}
    for row in rows:
        category = row["category"] or "all"
        stem, target = QUALITATIVE.get(category, ("", default_target))
        if category not in chosen or Path(row["path"]).stem == stem:
            chosen[category] = (row, target)
    for category, (row, target) in sorted(chosen.items()):
        stem = Path(row["path"]).stem
        rgb = load_image(row["path"])
        ref_classes = experiments.reference_class_map(rgb, config["params"])
        images = {"original": rgb}
        for name in _present(EXTENSION_CONFIGS + ["activity_only"], set(config["configs"])):
            spec = config["configs"][name]
            cfg = CodecConfig.for_experiment(QuantMode(spec["mode"]), 50, **spec["params"])
            try:
                rc = encode_to_target(rgb, cfg, target)
            except ValueError:
                continue
            cfg = CodecConfig.for_experiment(QuantMode(spec["mode"]), rc.quality, **spec["params"])
            label = f"{plots.config_label(name)}\n{rc.bpp:.3f} bpp, q{rc.quality}"
            images[label] = decode_gu(rc.data, cfg)[0]
            if name == "adaptive_ctx_dir":
                plots.plot_class_map(rgb, rc.info["class_map"], qual / f"classmap_{category}_{stem}.png")
                plots.plot_direction_map(rgb, rc.info["direction_map"],
                                         qual / f"directions_{category}_{stem}.png")  # fmt: skip
        tag = f"{target:g}".replace(".", "p")
        for cls in BlockClass:
            box = _best_box(ref_classes, cls, rgb.shape[:2])
            if box is not None:
                plots.save_crops(images, box,
                                 qual / f"crops_{category}_{stem}_{cls.name.lower()}_{tag}bpp.png")  # fmt: skip


def merge_partial_sweep(config: dict, out: Path, names: list[str]) -> None:
    """Sweep only `names` and replace their rows in out/results.csv."""
    import csv

    unknown = set(names) - set(config["configs"])
    if unknown:
        raise ValueError(f"unknown configs {sorted(unknown)}")
    partial = {**config, "configs": {n: config["configs"][n] for n in names}, "modes": names}
    experiments.run_sweep(partial, out / "partial")
    with open(out / "results.csv", newline="") as fh:
        kept = [r for r in csv.DictReader(fh) if r["config"] not in names]
    with open(out / "partial" / "results.csv", newline="") as fh:
        new = list(csv.DictReader(fh))
    with open(out / "results.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=experiments.RESULT_COLUMNS)
        writer.writeheader()
        writer.writerows(kept + new)


REGION_METRICS = ["psnr_gt_text", "psnr_gt_picture", "psnr_gt_background",
                  "ssim_gt_text", "ssim_gt_picture"]  # fmt: skip


def make_region_tables(config: dict, rows: list[dict], out: Path) -> None:
    """Region-wise results on images with ground-truth region masks (skipped otherwise).

    BD-rate uses the WHOLE-image bpp as rate and the region's PSNR / SSIM as quality: "how
    many more bits does the whole file need for the same quality inside the text (picture,
    background) regions". The masks are human annotations, not the codec's classes.
    """
    region_rows = [r for r in rows if r.get("psnr_gt_text") is not None]
    if not region_rows:
        return
    available = {r["config"] for r in region_rows}
    tables, figures = out / "tables", out / "figures"
    tested = [c for c in config["configs"] if c != "fixed" and c in available]
    analysis.write_table(
        analysis.bd_summary(region_rows, "fixed", tested, ["y_psnr", *REGION_METRICS]),
        tables / "bd_regions_vs_fixed",
        "Region-wise BD-rate vs fixed (rate = whole-image bpp; quality inside each "
        "ground-truth region)",
    )
    analysis.write_table(
        analysis.matched_table(region_rows, ["y_psnr", *REGION_METRICS, "bilevel_fraction"]),
        tables / "matched_regions",
        "Region-wise quality at matched bitrate (target sweep, mean over images)",
    )
    panel = _present(["fixed", "fixed_bilevel", "adaptive_ctx_bilevel", "libjpeg"], available)
    for metric in ("psnr_gt_text", "psnr_gt_picture", "psnr_gt_background"):
        plots.plot_rd_curves(out / "results.csv", metric, figures / f"rd_{metric}.png", panel)


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - config path, --out, optional --skip-* switches.
    Output: exit code 0; every table and figure under --out (see module doc).
    """
    parser = argparse.ArgumentParser(prog="run_experiments", description=__doc__.splitlines()[0])
    parser.add_argument("config")
    parser.add_argument("--out", default="results")
    parser.add_argument("--skip-sweep", action="store_true", help="reuse out/results.csv")
    parser.add_argument(
        "--only-configs",
        help="comma-separated config names: sweep only these and merge them into an existing "
        "out/results.csv (rows of other configs are kept)",
    )
    parser.add_argument("--skip-sensitivity", action="store_true")
    parser.add_argument("--skip-qualitative", action="store_true")
    parser.add_argument("--qualitative-bpp", type=float, default=0.5)
    parser.add_argument("--sensitivity-qualities", default="20,35,50,65,80")
    args = parser.parse_args(argv)
    config = experiments.load_experiment_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.only_configs:
        merge_partial_sweep(config, out, args.only_configs.split(","))
        print(f"partial sweep merged into {out / 'results.csv'}", flush=True)
    elif not (args.skip_sweep and (out / "results.csv").exists()):
        experiments.run_sweep(config, out)
        print(f"sweep done: {out / 'results.csv'}", flush=True)
    make_tables_and_figures(config, out)
    make_region_tables(config, analysis.load_results(out / "results.csv"), out)
    print("tables and figures done", flush=True)
    if not args.skip_sensitivity:
        qualities = [int(q) for q in args.sensitivity_qualities.split(",")]
        run_stability_and_sensitivity(config, out, qualities)
        print("stability and sensitivity done", flush=True)
    if not args.skip_qualitative:
        make_qualitative(config, out, args.qualitative_bpp)
        make_bilevel_qualitative(config, out)
        print("qualitative figures done", flush=True)
    (out / "experiment_config.json").write_text(json.dumps(config, indent=2))
    print(f"results written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
