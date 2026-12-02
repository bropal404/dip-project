# OWNER: Ujjwal (extended by Gopal for the extensions, agreed 2026-11-25)
"""Figures: rate-distortion curves, class maps, crops, and the extension/analysis plots.

Figures are built with matplotlib's object-oriented API (no pyplot), so no display or global
backend is needed.

Colour rules (validated with the dataviz palette validator, light mode):
  * Each configuration keeps ONE colour in every figure (_CONFIG_COLORS). Configs take
    consecutive slots of the reference categorical palette in legend order, so each panel
    (proposal configs = slots 1-5, extension configs = slots 4-8) passes the adjacent-pair
    CVD and normal-vision checks. Baselines are neutral: FIXED is dark grey (solid),
    libjpeg is light grey (dashed) - they are references, not series hues.
  * Bi-level panel (fixed, fixed_bilevel, adaptive_ctx and variants): fixed_bilevel reuses
    slot 1 because that panel never shows activity_only; the "all classes" ablation and the
    adaptive + bi-level config are drawn as dashed variants of their parent's hue.
  * Block classes (Flat / EdgeText / Texture) use slots 1-3, which pass all-pairs.
  * Several hues are below 3:1 contrast on the surface, so every figure has a legend and
    distinct marker shapes, and every figure has a matching table in results/tables.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from lib.config import BLOCK_SIZE, BlockClass, EdgeDirection

# --- palette (reference instance, light mode) ----------------------------------------
_SURFACE = "#fcfcfb"
_INK = "#0b0b0b"
_INK_2 = "#52514e"
_MUTED = "#898781"
_GRID = "#e1e0d9"
_AXIS = "#c3c2b7"
_SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

_CONFIG_ORDER = [
    "fixed", "fixed_deblock", "activity_only", "tm5", "literal", "adaptive_no_filters", "full_pipeline",
    "adaptive_ctx", "adaptive_ctx_dir", "adaptive_ctx_dir_filters", "libjpeg",
    "fixed_bilevel", "fixed_bilevel_all", "adaptive_ctx_bilevel",
]  # fmt: skip
BILEVEL_CONFIGS = {"fixed_bilevel", "fixed_bilevel_all", "adaptive_ctx_bilevel"}
_CONFIG_COLORS = {
    "fixed": _INK_2,
    "fixed_deblock": _INK_2,  # variant of fixed: same hue, dotted line
    "activity_only": _SLOTS[0],
    "tm5": _SLOTS[1],
    "literal": _SLOTS[2],
    "adaptive_no_filters": _SLOTS[3],
    "full_pipeline": _SLOTS[4],
    "adaptive_ctx": _SLOTS[5],
    "adaptive_ctx_dir": _SLOTS[6],
    "adaptive_ctx_dir_filters": _SLOTS[7],
    "literal_ctx": _SLOTS[2],  # variant of literal: same hue, dashed line
    "libjpeg": _MUTED,
    "fixed_bilevel": _SLOTS[0],
    "fixed_bilevel_all": _SLOTS[0],  # ablation of fixed_bilevel: same hue, dashed
    "adaptive_ctx_bilevel": _SLOTS[5],  # variant of adaptive_ctx: same hue, dashed
}
_CONFIG_LINESTYLES = {
    "libjpeg": "--", "literal_ctx": "--", "fixed_deblock": ":",
    "fixed_bilevel_all": "--", "adaptive_ctx_bilevel": "--",
}  # fmt: skip
_CONFIG_LABELS = {
    "fixed": "fixed (baseline)",
    "activity_only": "activity-only",
    "tm5": "activity-only, TM5",
    "literal": "adaptive, literal formula",
    "adaptive_no_filters": "adaptive",
    "full_pipeline": "adaptive + filters",
    "adaptive_ctx": "+ context side info",
    "adaptive_ctx_dir": "+ context + directional",
    "adaptive_ctx_dir_filters": "+ context + directional + filters",
    "fixed_deblock": "fixed + deblocking",
    "literal_ctx": "adaptive, literal + context",
    "libjpeg": "libjpeg (external ref.)",
    "fixed_bilevel": "fixed + bi-level text blocks",
    "fixed_bilevel_all": "fixed + bi-level, any class",
    "adaptive_ctx_bilevel": "+ context + bi-level",
}
_MARKERS = ["o", "o", "s", "^", "D", "v", "P", "X", "<", ">", "*", "h"]
_CLASS_COLORS = {
    BlockClass.FLAT: _SLOTS[0],
    BlockClass.EDGE_TEXT: _SLOTS[1],
    BlockClass.TEXTURE: _SLOTS[2],
}
_DIRECTION_COLORS = {EdgeDirection.HORIZONTAL: _SLOTS[0], EdgeDirection.VERTICAL: _SLOTS[1]}

_METRICS = {
    "psnr": "PSNR, RGB (dB)",
    "y_psnr": "Y-PSNR (dB)",
    "ssim": "SSIM",
    "ms_ssim": "MS-SSIM",
    "gmsd": "GMSD (lower is better)",
    "psnr_edge": "EdgeText-region Y-PSNR (dB)",
    "psnr_flat": "Flat-region Y-PSNR (dB)",
    "psnr_texture": "Texture-region Y-PSNR (dB)",
    "blocking_ratio": "blocking ratio (1 = no grid)",
    "ringing": "ringing near edges (grey levels)",
    "cer": "OCR character error rate",
    "psnr_gt_text": "Y-PSNR in annotated text regions (dB)",
    "psnr_gt_picture": "Y-PSNR in annotated picture regions (dB)",
    "psnr_gt_background": "Y-PSNR in unannotated background (dB)",
}


def _hex_rgb(color: str) -> tuple[float, float, float]:
    return tuple(int(color[i : i + 2], 16) / 255.0 for i in (1, 3, 5))  # type: ignore[return-value]


def _figure(w: float, h: float) -> Figure:
    fig = Figure(figsize=(w, h), constrained_layout=True, facecolor=_SURFACE)
    return fig


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_AXIS)
    ax.tick_params(colors=_INK_2, labelsize=8)
    ax.grid(color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, color=_INK, fontsize=10, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=_INK_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=_INK_2, fontsize=9)


def _legend(ax, **kw) -> None:
    ax.legend(**{"fontsize": 7.5, "frameon": False, "labelcolor": _INK_2, **kw})


def _save(fig: Figure, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=_SURFACE)
    return out_path


def _config_style(config: str) -> dict:
    idx = _CONFIG_ORDER.index(config) if config in _CONFIG_ORDER else len(_CONFIG_ORDER) - 1
    return {
        "color": _CONFIG_COLORS.get(config, _MUTED),
        "marker": _MARKERS[idx % len(_MARKERS)],
        "linestyle": _CONFIG_LINESTYLES.get(config, "-"),
        "label": _CONFIG_LABELS.get(config, config),
        "linewidth": 1.5,
        "markersize": 5,
        "markeredgecolor": _SURFACE,
        "markeredgewidth": 0.8,
    }


def _sorted_configs(configs) -> list[str]:
    return sorted(configs, key=lambda c: _CONFIG_ORDER.index(c) if c in _CONFIG_ORDER else 99)


def _read_rows(results_csv: str | Path) -> list[dict]:
    with open(results_csv, newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# Rate-distortion
# ---------------------------------------------------------------------------


def plot_rd_curves(
    results_csv: str | Path,
    metric: str,
    out_path: str | Path,
    configs: list[str] | None = None,
    categories: list[str] | None = None,
) -> Path:
    """
    Input:  results_csv - from evaluation.experiments.run_sweep;
            metric - a key of _METRICS; out_path - PNG path;
            configs - subset of configs to draw (default all); categories - subset.
    Output: path of a figure with metric vs bpp, one line per config, one panel per category.
            Points are the mean over the images of a category at each quality (quality
            sweep only; rows without a "sweep" column are treated as quality rows).
    """
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {sorted(_METRICS)}, got {metric!r}")
    groups: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in _read_rows(results_csv):
        if row.get("sweep", "quality") != "quality" or row.get(metric) in ("", None):
            continue
        if configs is not None and row["config"] not in configs:
            continue
        category = row["category"] or "all"
        if categories is not None and category not in categories:
            continue
        groups[category][row["config"]][int(float(row["quality"]))].append(
            (float(row["bpp"]), float(row[metric]))
        )
    if not groups:
        raise ValueError(f"no usable rows for metric {metric!r} in {results_csv}")
    cats = sorted(groups)
    fig = _figure(4.6 * len(cats), 3.6)
    axes = fig.subplots(1, len(cats), squeeze=False)[0]
    for ax, category in zip(axes, cats, strict=True):
        for config in _sorted_configs(groups[category]):
            points = sorted(
                tuple(np.mean(v, axis=0)) for v in groups[category][config].values()
            )
            ax.plot(*zip(*points, strict=True), **_config_style(config))
        _style(ax, category, "bits per pixel (total, incl. side info)", _METRICS[metric])
        _legend(ax)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Class / direction maps and crops
# ---------------------------------------------------------------------------


def _overlay(rgb: np.ndarray, block_map: np.ndarray, colors: dict) -> np.ndarray:
    height, width = rgb.shape[:2]
    lut = np.zeros((max(int(k) for k in colors) + 1, 4))
    for key, color in colors.items():
        lut[int(key)] = (*_hex_rgb(color), 0.45)
    over = lut[np.clip(block_map, 0, len(lut) - 1)]
    over = np.repeat(np.repeat(over, BLOCK_SIZE, axis=0), BLOCK_SIZE, axis=1)
    return over[:height, :width]


def _check_cover(rgb: np.ndarray, block_map: np.ndarray) -> None:
    height, width = rgb.shape[:2]
    if (
        block_map.ndim != 2
        or block_map.shape[0] * BLOCK_SIZE < height
        or block_map.shape[1] * BLOCK_SIZE < width
    ):
        raise ValueError(f"block map {block_map.shape} does not cover image {rgb.shape[:2]}")


def plot_class_map(rgb: np.ndarray, class_map: np.ndarray, out_path: str | Path) -> Path:
    """
    Input:  rgb - uint8 (H, W, 3); class_map - uint8 (nby, nbx); out_path - PNG path.
    Output: path of a figure: image with a semi-transparent colour overlay per 8x8 block
            (Flat / EdgeText / Texture) and a legend.
    """
    rgb = np.asarray(rgb)
    class_map = np.asarray(class_map)
    _check_cover(rgb, class_map)
    height, width = rgb.shape[:2]
    fig = _figure(7, 7 * height / max(width, 1) + 0.4)
    ax = fig.subplots()
    ax.imshow(rgb, interpolation="nearest")
    ax.imshow(_overlay(rgb, class_map, _CLASS_COLORS), interpolation="nearest")
    ax.set_axis_off()
    shares = {c: float(np.mean(class_map == c)) for c in BlockClass}
    ax.legend(
        handles=[
            Patch(color=_CLASS_COLORS[c], alpha=0.7, label=f"{c.name} ({100 * shares[c]:.0f}%)")
            for c in BlockClass
        ],
        loc="lower right",
        fontsize=8,
    )
    return _save(fig, out_path)


def plot_direction_map(
    rgb: np.ndarray, direction_map: np.ndarray, out_path: str | Path
) -> Path:
    """EdgeText directions over the image: HORIZONTAL / VERTICAL coloured, MIXED clear."""
    rgb = np.asarray(rgb)
    direction_map = np.asarray(direction_map)
    _check_cover(rgb, direction_map)
    height, width = rgb.shape[:2]
    colors = {EdgeDirection.MIXED: _SURFACE, **_DIRECTION_COLORS}
    over = _overlay(rgb, direction_map, colors)
    over[..., 3] = np.where(
        np.repeat(np.repeat(direction_map == 0, 8, 0), 8, 1)[:height, :width], 0.0, 0.55
    )
    fig = _figure(7, 7 * height / max(width, 1) + 0.4)
    ax = fig.subplots()
    ax.imshow(rgb, interpolation="nearest")
    ax.imshow(over, interpolation="nearest")
    ax.set_axis_off()
    ax.legend(
        handles=[
            Patch(color=_DIRECTION_COLORS[d], alpha=0.7, label=f"{d.name.lower()} edges")
            for d in _DIRECTION_COLORS
        ],
        loc="lower right",
        fontsize=8,
    )
    return _save(fig, out_path)


def config_label(config: str) -> str:
    """Human-readable name of a configuration (as used in every legend)."""
    return _CONFIG_LABELS.get(config, config)


def plot_bilevel_map(rgb: np.ndarray, bilevel_map: np.ndarray, out_path: str | Path) -> Path:
    """Image with the blocks coded in the bi-level mode highlighted (others left clear)."""
    rgb = np.asarray(rgb)
    bilevel_map = np.asarray(bilevel_map)
    _check_cover(rgb, bilevel_map)
    height, width = rgb.shape[:2]
    color = _CONFIG_COLORS["fixed_bilevel"]
    over = _overlay(rgb, bilevel_map, {0: _SURFACE, 1: color})
    over[..., 3] = np.where(
        np.repeat(np.repeat(bilevel_map == 0, 8, 0), 8, 1)[:height, :width], 0.0, 0.55
    )
    fig = _figure(7, 7 * height / max(width, 1) + 0.4)
    ax = fig.subplots()
    ax.imshow(rgb, interpolation="nearest")
    ax.imshow(over, interpolation="nearest")
    ax.set_axis_off()
    share = 100 * float(np.mean(bilevel_map))
    ax.legend(handles=[Patch(color=color, alpha=0.7, label=f"bi-level block ({share:.0f}%)")],
              loc="lower right", fontsize=8)  # fmt: skip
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
    n = len(images)
    cols = n if n < 4 else -(-n // 2)  # two rows from four panels up
    rows = -(-n // cols)
    fig = _figure(3.0 * cols, (3.0 * h / w + 0.4) * rows)
    axes = np.atleast_1d(fig.subplots(rows, cols, squeeze=False)).ravel()
    for ax, (label, img) in zip(axes, images.items(), strict=False):
        if top + h > img.shape[0] or left + w > img.shape[1]:
            raise ValueError(f"crop box {box} is outside image {label!r} {img.shape[:2]}")
        ax.imshow(img[top : top + h, left : left + w], interpolation="nearest")
        ax.set_title(label, fontsize=8, color=_INK)
        # 2 px black frame around the photo (line widths are in points).
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(2 * 72 / fig.dpi)
    for ax in axes[n:]:
        ax.set_axis_off()
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Extension and analysis figures
# ---------------------------------------------------------------------------


def plot_dct_masks(edge_cutoff: int, band: int, out_path: str | Path) -> Path:
    """
    The 8x8 DCT basis images, once per EdgeText direction, with the coefficients that
    keep the unscaled quantizer (high frequency AND inside the direction band) framed.
    """
    from encoder.quantization import directional_mask, low_mid_mask
    from encoder.transform import idct2_blocks

    impulses = np.zeros((8, 8, 8, 8))
    for u in range(8):
        for v in range(8):
            impulses[u, v, u, v] = 1.0
    bases = idct2_blocks(impulses)  # bases[u, v] = basis image of coefficient (u, v)
    titles = {
        EdgeDirection.MIXED: "mixed: all high frequencies kept",
        EdgeDirection.HORIZONTAL: f"horizontal edges: columns 0..{band} kept",
        EdgeDirection.VERTICAL: f"vertical edges: rows 0..{band} kept",
    }
    fig = _figure(12, 4.4)
    high = ~low_mid_mask(edge_cutoff)
    for ax, d in zip(fig.subplots(1, 3), EdgeDirection, strict=True):
        protected = high & directional_mask(d, band)
        mosaic = np.ones((8 * 9 + 1, 8 * 9 + 1))
        for u in range(8):
            for v in range(8):
                basis = bases[u, v]
                basis = (basis - basis.min()) / max(np.ptp(basis), 1e-12)
                mosaic[1 + 9 * u : 9 + 9 * u, 1 + 9 * v : 9 + 9 * v] = basis
        ax.imshow(mosaic, cmap="gray", interpolation="nearest")
        for u, v in zip(*np.nonzero(protected), strict=True):
            ax.add_patch(
                Rectangle((9 * v + 0.5, 9 * u + 0.5), 8, 8, fill=False, ec=_SLOTS[1], lw=1.6)
            )
        for u, v in zip(*np.nonzero(~high), strict=True):
            ax.add_patch(
                Rectangle((9 * v + 0.5, 9 * u + 0.5), 8, 8, fill=False, ec=_SLOTS[0], lw=0.8)
            )
        ax.set_title(titles[d], fontsize=9, color=_INK, loc="left")
        ax.set_axis_off()
    fig.legend(
        handles=[
            Patch(fc="none", ec=_SLOTS[0], label="low/mid: scaled by block scale"),
            Patch(fc="none", ec=_SLOTS[1], label="high, protected: unscaled quality matrix"),
            Patch(fc="none", ec=_MUTED, label="unframed high: scaled (coarser)"),
        ],
        loc="lower center",
        ncol=3,
        fontsize=8,
        frameon=False,
    )
    return _save(fig, out_path)


def plot_bit_allocation(
    table: list[dict], target_bpp: float, out_path: str | Path, configs: list[str] | None = None
) -> Path:
    """
    100%-free stacked bars of bpp per reference class (+ side info, chroma) for each config
    at one target bpp, one panel per category (rows from evaluation.analysis.bit_allocation).
    """
    parts = [
        ("bpp_luma_flat", "luma, Flat blocks", _SLOTS[0]),
        ("bpp_luma_edge", "luma, EdgeText blocks", _SLOTS[1]),
        ("bpp_luma_texture", "luma, Texture blocks", _SLOTS[2]),
        ("bpp_side", "side info", _SLOTS[3]),
        ("bpp_chroma", "chroma", _MUTED),
    ]
    rows = [r for r in _select(table, configs) if r["target_bpp"] == target_bpp]
    cats = sorted({r["category"] for r in rows})
    if not cats:
        raise ValueError(f"no bit-allocation rows at {target_bpp} bpp")
    fig = _figure(5.2 * len(cats), 4.2)
    for ax, cat in zip(fig.subplots(1, len(cats), squeeze=False)[0], cats, strict=True):
        rs = sorted(
            (r for r in rows if r["category"] == cat),
            key=lambda r: _CONFIG_ORDER.index(r["config"]) if r["config"] in _CONFIG_ORDER else 99,
        )
        y = np.arange(len(rs))
        left = np.zeros(len(rs))
        for key, label, color in parts:
            values = np.array([r[key] or 0.0 for r in rs])
            ax.barh(y, values, left=left, height=0.6, color=color, label=label,
                    edgecolor=_SURFACE, linewidth=1.0)  # fmt: skip
            left += values
        ax.set_yticks(y, [_CONFIG_LABELS.get(r["config"], r["config"]) for r in rs])
        ax.invert_yaxis()
        _style(ax, f"{cat}: where the bits go at {target_bpp} bpp", "bits per pixel")
        ax.grid(axis="y", visible=False)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(parts), fontsize=8,
               frameon=False, labelcolor=_INK_2)  # fmt: skip
    return _save(fig, out_path)


def _select(rows: list[dict], configs: list[str] | None) -> list[dict]:
    """Rows of the given configs; None = every config except the bi-level panel's."""
    if configs is None:
        return [r for r in rows if r["config"] not in BILEVEL_CONFIGS]
    return [r for r in rows if r["config"] in configs]


def plot_region_quality(
    table: list[dict], target_bpp: float, out_path: str | Path, configs: list[str] | None = None
) -> Path:
    """Dot plot: Y-PSNR inside Flat / EdgeText / Texture blocks per config at one target."""
    regions = [("psnr_flat", "Flat"), ("psnr_edge", "EdgeText"), ("psnr_texture", "Texture")]
    rows = [r for r in _select(table, configs) if r["target_bpp"] == target_bpp]
    cats = sorted({r["category"] for r in rows})
    if not cats:
        raise ValueError(f"no rows at {target_bpp} bpp")
    fig = _figure(5.2 * len(cats), 3.8)
    for ax, cat in zip(fig.subplots(1, len(cats), squeeze=False)[0], cats, strict=True):
        rs = [r for r in rows if r["category"] == cat]
        configs = _sorted_configs({r["config"] for r in rs})
        by = {r["config"]: r for r in rs}
        for i, (key, _) in enumerate(regions):
            for j, config in enumerate(configs):
                value = by[config][key]
                if value is None:
                    continue
                style = _config_style(config)
                ax.plot(i + (j - len(configs) / 2) * 0.08, value, linestyle="none",
                        marker=style["marker"], color=style["color"], markersize=6,
                        label=style["label"] if i == 0 else None)  # fmt: skip
        ax.set_xticks(range(len(regions)), [name for _, name in regions])
        _style(ax, f"{cat}: quality by region at {target_bpp} bpp", "", "region Y-PSNR (dB)")
        _legend(ax, fontsize=7)
    return _save(fig, out_path)


def plot_legibility(
    table: list[dict], originals: list[dict], out_path: str | Path, configs: list[str]
) -> Path:
    """Minimum legible font size vs target bpp, one line per config, panel per background."""
    bgs = sorted({r["background"] for r in table})
    if not bgs:
        raise ValueError("no legibility rows")
    fig = _figure(4.8 * len(bgs), 3.6)
    for ax, bg in zip(fig.subplots(1, len(bgs), squeeze=False)[0], bgs, strict=True):
        for config in _sorted_configs(configs):
            pts = sorted(
                (r["target_bpp"], r["min_legible_px"])
                for r in table
                if r["config"] == config and r["background"] == bg and r["min_legible_px"]
            )
            if pts:
                ax.plot(*zip(*pts, strict=True), **_config_style(config))
        for o in originals:
            if o["background"] == bg and o["min_legible_px"]:
                ax.axhline(o["min_legible_px"], color=_MUTED, linestyle=":", linewidth=1.2,
                           label="uncompressed")  # fmt: skip
        _style(ax, f"{bg} background", "target bits per pixel",
               "smallest legible font (px, lower is better)")  # fmt: skip
        _legend(ax)
    return _save(fig, out_path)


def plot_overhead(table: list[dict], out_path: str | Path, configs: list[str]) -> Path:
    """Side-info share of the file vs bpp (quality sweep means), panel per category."""
    cats = sorted({r["category"] for r in table})
    fig = _figure(4.6 * len(cats), 3.5)
    for ax, cat in zip(fig.subplots(1, len(cats), squeeze=False)[0], cats, strict=True):
        for config in _sorted_configs(configs):
            pts = sorted(
                (r["bpp"], 100 * r["side_info_fraction"])
                for r in table
                if r["category"] == cat and r["config"] == config and r["bpp"] is not None
            )
            if pts:
                ax.plot(*zip(*pts, strict=True), **_config_style(config))
        _style(ax, cat, "bits per pixel", "side info (% of file)")
        _legend(ax)
    return _save(fig, out_path)


def plot_filter_effect(table: list[dict], out_path: str | Path) -> Path:
    """Paired off/on values of the post-filters, two separate panels (no dual axis)."""
    metrics = [("blocking_ratio", "blocking ratio (1 = no grid)"),
               ("psnr_edge", "EdgeText-region Y-PSNR (dB)"),
               ("y_psnr", "Y-PSNR (dB)")]  # fmt: skip
    cats = sorted({r["category"] for r in table})
    fig = _figure(4.2 * len(metrics), 3.4 * len(cats))
    axes = fig.subplots(len(cats), len(metrics), squeeze=False)
    for row_axes, cat in zip(axes, cats, strict=True):
        rs = sorted((r for r in table if r["category"] == cat), key=lambda r: r["target_bpp"])
        x = [r["target_bpp"] for r in rs]
        for ax, (m, label) in zip(row_axes, metrics, strict=True):
            ax.plot(x, [r[f"{m}_off"] for r in rs], marker="o", color=_CONFIG_COLORS["adaptive_no_filters"],
                    linewidth=1.5, label="filters off")  # fmt: skip
            ax.plot(x, [r[f"{m}_on"] for r in rs], marker="s", color=_CONFIG_COLORS["full_pipeline"],
                    linewidth=1.5, label="filters on")  # fmt: skip
            _style(ax, cat, "target bits per pixel", label)
            _legend(ax)
    return _save(fig, out_path)


def plot_sensitivity(summary: list[dict], out_path: str | Path) -> Path:
    """Median BD-rate vs threshold factor, one line per parameter, panel per split/category."""
    panels = sorted({(r["split"], r["category"]) for r in summary})
    params = sorted({r["param"] for r in summary})
    fig = _figure(4.2 * len(panels), 3.5)
    for ax, (split, cat) in zip(fig.subplots(1, len(panels), squeeze=False)[0], panels, strict=True):
        for i, p in enumerate(params):
            pts = sorted(
                (r["factor"], r["bd_rate_median"])
                for r in summary
                if r["split"] == split and r["category"] == cat and r["param"] == p
                and r["bd_rate_median"] is not None
            )
            if pts:
                ax.plot(*zip(*pts, strict=True), marker=_MARKERS[i], color=_SLOTS[i],
                        linewidth=1.5, label=p)  # fmt: skip
        ax.axhline(0, color=_AXIS, linewidth=0.8)
        _style(ax, f"{cat} ({split})", "threshold x factor", "median BD-rate vs fixed (%)")
        _legend(ax)
    return _save(fig, out_path)


def plot_class_stability(summary: list[dict], out_path: str | Path) -> Path:
    """Stacked class shares (mean over images) for each category x split."""
    rows = sorted(summary, key=lambda r: (r["category"], r["split"] != "calibration"))
    labels = [f"{r['category']}\n{r['split']} (n={r['n']})" for r in rows]
    fig = _figure(1.6 + 1.3 * len(rows), 3.6)
    ax = fig.subplots()
    bottom = np.zeros(len(rows))
    for cls, key in ((BlockClass.FLAT, "frac_flat_mean"), (BlockClass.EDGE_TEXT, "frac_edge_mean"),
                     (BlockClass.TEXTURE, "frac_texture_mean")):  # fmt: skip
        values = np.array([100 * r[key] for r in rows])
        ax.bar(range(len(rows)), values, bottom=bottom, width=0.6, color=_CLASS_COLORS[cls],
               edgecolor=_SURFACE, linewidth=1.0, label=cls.name)  # fmt: skip
        for i, v in enumerate(values):
            if v >= 8:
                ax.text(i, bottom[i] + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7,
                        color="#ffffff")  # fmt: skip
        bottom += values
    ax.set_xticks(range(len(rows)), labels, fontsize=7)
    _style(ax, "Block classes: calibration vs test", "", "share of blocks (%)")
    ax.grid(axis="x", visible=False)
    _legend(ax, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return _save(fig, out_path)
