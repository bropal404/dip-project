# OWNER: Gopal
"""Interactive demo: the baseline codec vs our best codec at the same file size.

Usage:
    uv sync --extra demo
    uv run python -m scripts.demo [--config configs/experiment.toml] [--port 7860]

What a compression demo has to show, and where each part is below:
    1. Same budget      - both codecs are rate-controlled to one target bits-per-pixel, so
                          only quality differs (compress).
    2. Numbers          - real file size, compression ratio, Y-PSNR, SSIM (score_card).
    3. Zoom             - artifacts are invisible at full size; a 4x nearest-neighbour crop
                          shows them. Click any image to move it (zoom, default_center).
    4. Why              - where each codec's error is, and which blocks went bi-level
                          (error_maps, decision_map).
    5. Whole trade-off  - quality vs size curve for this image (rd_curve).
    6. Real files       - the two .gu files can be downloaded.

The two codecs:
    baseline - fixed quantization, one JPEG matrix scaled by quality (JPEG-style).
    ours     - the same, plus bi-level text blocks (encoder/bilevel.py): our best result.
Codec thresholds come from the [codec] table of the experiment config (calibrated values).
"""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from decoder.pipeline import decode_gu
from encoder.pipeline import encode_image
from encoder.ratecontrol import encode_to_target
from evaluation.compare import highlight_diff
from evaluation.metrics import ssim, y_psnr
from lib.config import BLOCK_SIZE, CodecConfig, QuantMode

CODECS = {  # key -> (label, bi-level on?, plot style name in evaluation.plots)
    "baseline": ("Baseline: fixed quantization (JPEG-style)", False, "fixed"),
    "ours": ("Ours: + bi-level text blocks", True, "fixed_bilevel"),
}
CROP = 96  # zoom window (pixels of the original)
ZOOM = 4  # nearest-neighbour magnification, so single pixels stay visible
RD_QUALITIES = (10, 20, 30, 40, 50, 60, 70, 80, 90)
_BILEVEL_TINT = np.array([42.0, 120.0, 214.0])  # blue, the "ours" colour of the report plots


def _config(params: dict, bilevel: bool, quality: int = 50) -> CodecConfig:
    return CodecConfig.for_experiment(QuantMode.FIXED, quality, **{**params, "bilevel": bilevel})


def compress(rgb: np.ndarray, target_bpp: float, params: dict) -> dict:
    """
    Input:  rgb - uint8 (H, W, 3); target_bpp - file-size budget; params - [codec] table.
    Output: {"original": rgb, "baseline": {...}, "ours": {...}} where each codec entry has
            data (bytes), decoded (uint8 RGB), bpp, quality, psnr, ssim and bilevel_map.
            Raise ValueError if the budget is below the smallest file a codec can make.
    """
    rgb = np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)
    result: dict = {"original": rgb}
    for key, (_, bilevel, _) in CODECS.items():
        rc = encode_to_target(rgb, _config(params, bilevel), target_bpp)
        decoded, _ = decode_gu(rc.data, _config(params, bilevel, rc.quality))
        result[key] = {
            "data": rc.data,
            "decoded": decoded,
            "bpp": rc.bpp,
            "quality": rc.quality,
            "psnr": y_psnr(rgb, decoded),
            "ssim": ssim(rgb, decoded),
            "bilevel_map": rc.info["bilevel_map"],
        }
    return result


def score_card(result: dict) -> str:
    """Markdown table: file size, compression ratio, quality for both codecs."""
    h, w = result["original"].shape[:2]
    raw_bytes = h * w * 3  # uncompressed 24-bit RGB
    rows = []
    for key, (label, _, _) in CODECS.items():
        r = result[key]
        n = len(r["data"])
        share = 100 * r["bilevel_map"].mean()
        rows.append(
            f"| {label} | {n / 1024:.1f} KB | {r['bpp']:.3f} | {raw_bytes / n:.0f} : 1 | "
            f"**{r['psnr']:.2f} dB** | {r['ssim']:.4f} | {share:.0f}% |"
        )
    gain = result["ours"]["psnr"] - result["baseline"]["psnr"]
    return (
        f"Uncompressed: {raw_bytes / 1024:.0f} KB ({w}×{h}, 24-bit RGB).\n\n"
        "| codec | file | bits/pixel | ratio | Y-PSNR | SSIM | blocks bi-level |\n"
        "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
        f"**At the same budget ours is {gain:+.2f} dB.** "
        "(PSNR: higher is better; +3 dB ≈ half the squared error.)"
    )


def default_center(result: dict) -> tuple[int, int]:
    """(x, y) of the densest cluster of bi-level blocks, else the baseline's worst error."""
    bl = result["ours"]["bilevel_map"].astype(float)
    if bl.any():
        density = uniform_filter(bl, size=CROP // BLOCK_SIZE, mode="constant")
        by, bx = np.unravel_index(np.argmax(density), density.shape)
        return int(bx * BLOCK_SIZE + BLOCK_SIZE // 2), int(by * BLOCK_SIZE + BLOCK_SIZE // 2)
    err = np.abs(result["original"].astype(float) - result["baseline"]["decoded"]).sum(axis=2)
    y, x = np.unravel_index(np.argmax(uniform_filter(err, size=CROP // 2)), err.shape)
    return int(x), int(y)


def zoom(result: dict, center: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CROP x CROP window around center (clamped to the image), magnified ZOOM times,
    for the original, the baseline and ours."""
    h, w = result["original"].shape[:2]
    size_y, size_x = min(CROP, h), min(CROP, w)
    y0 = int(np.clip(center[1] - size_y // 2, 0, h - size_y))
    x0 = int(np.clip(center[0] - size_x // 2, 0, w - size_x))
    images = (result["original"], result["baseline"]["decoded"], result["ours"]["decoded"])
    crops = [im[y0 : y0 + size_y, x0 : x0 + size_x] for im in images]
    return tuple(np.repeat(np.repeat(c, ZOOM, 0), ZOOM, 1) for c in crops)  # type: ignore[return-value]


def error_maps(result: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel error drawn in red, on one shared scale so the two maps are comparable."""
    rgb = result["original"]
    peak = max(
        int(np.abs(rgb.astype(int) - result[k]["decoded"]).sum(axis=2).max()) for k in CODECS
    )
    return tuple(  # type: ignore[return-value]
        highlight_diff(rgb, result[k]["decoded"], max(peak, 1))[0] for k in CODECS
    )


def decision_map(result: dict) -> np.ndarray:
    """The original with every block that ours coded bi-level tinted blue."""
    rgb = result["original"]
    h, w = rgb.shape[:2]
    on = np.repeat(np.repeat(result["ours"]["bilevel_map"].astype(bool), BLOCK_SIZE, 0),
                   BLOCK_SIZE, 1)[:h, :w, None]  # fmt: skip
    tinted = 0.45 * rgb + 0.55 * _BILEVEL_TINT
    return np.where(on, tinted, rgb).astype(np.uint8)


def rd_curve(rgb: np.ndarray, params: dict, result: dict | None = None,
             qualities=RD_QUALITIES):  # fmt: skip
    """
    Quality (Y-PSNR) vs file size for both codecs on this image, one point per quality
    setting. The operating point of the last compress() run is ringed if given.
    Output: matplotlib Figure.
    """
    from evaluation.plots import _config_style, _figure, _legend, _style

    rgb = np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)
    h, w = rgb.shape[:2]
    fig = _figure(6.0, 3.6)
    ax = fig.add_subplot(1, 1, 1)
    for key, (label, bilevel, style) in CODECS.items():
        points = []
        for q in qualities:
            cfg = _config(params, bilevel, q)
            data, _ = encode_image(rgb, cfg)
            decoded, _ = decode_gu(data, cfg)
            points.append((8 * len(data) / (h * w), y_psnr(rgb, decoded)))
        x, y = zip(*sorted(points), strict=True)
        ax.plot(x, y, **{**_config_style(style), "label": label})
        if result is not None:
            r = result[key]
            ax.plot(r["bpp"], r["psnr"], "o", markersize=11, markerfacecolor="none",
                    markeredgecolor=_config_style(style)["color"], markeredgewidth=1.5)  # fmt: skip
    _style(ax, "Quality vs file size on this image (up and left is better)",
           "bits per pixel (total file size)", "Y-PSNR (dB)")  # fmt: skip
    _legend(ax, loc="lower right")
    return fig


def build_app(params: dict, examples: list[str]):
    import gradio as gr

    from encoder.io import load_image

    out_dir = Path(tempfile.mkdtemp(prefix="gu_demo_"))

    def run(path, target):
        if path is None:
            raise gr.Error("choose or upload an image first")
        try:
            result = compress(load_image(path), target, params)
        except ValueError as exc:
            raise gr.Error(f"{exc}. Try a larger budget.") from exc
        files = []
        for key in CODECS:
            f = out_dir / f"{Path(path).stem}_{key}.gu"
            f.write_bytes(result[key]["data"])
            files.append(str(f))
        err_base, err_ours = error_maps(result)
        return (
            result, score_card(result), *zoom(result, default_center(result)),
            result["baseline"]["decoded"], result["ours"]["decoded"],
            err_base, err_ours, decision_map(result), files, None,
        )  # fmt: skip

    def move_zoom(result, evt: gr.SelectData):
        if result is None:
            raise gr.Error("press compress first")
        return zoom(result, (int(evt.index[0]), int(evt.index[1])))

    def plot(path, result):
        if path is None:
            raise gr.Error("choose or upload an image first")
        return rd_curve(load_image(path), params, result)

    base_label, ours_label = (CODECS[k][0] for k in CODECS)
    with gr.Blocks(title="Bi-level text blocks: .gu codec demo") as app:
        gr.Markdown(
            "## Same file size, better text\n"
            "Both codecs are squeezed to the **same file size**, so you only compare quality. "
            "*Ours* codes sharp text blocks as two grey levels plus a black/white mask "
            "instead of DCT coefficients, which removes the ringing around letters. "
            "Try a text image at 0.5–1 bits/pixel, then a photo to see that photos are unaffected."
        )
        state = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="1. pick or upload an image")
                if examples:
                    gr.Examples(examples, inputs=image)
            with gr.Column(scale=1):
                target = gr.Slider(0.25, 3.0, value=1.0, step=0.05,
                                   label="2. file-size budget (bits per pixel)")  # fmt: skip
                button = gr.Button("3. compress both", variant="primary")
                card = gr.Markdown()
                files = gr.File(label="the two .gu files", file_count="multiple")

        gr.Markdown("### Zoom (4×), click any image below to move it")
        with gr.Row():
            z_orig = gr.Image(label="original", interactive=False)
            z_base = gr.Image(label=base_label, interactive=False)
            z_ours = gr.Image(label=ours_label, interactive=False)
        with gr.Row():
            full_base = gr.Image(label=base_label, interactive=False)
            full_ours = gr.Image(label=ours_label, interactive=False)

        with gr.Accordion("Why: where the errors are and what ours changed", open=False):
            gr.Markdown("Red = error (same scale on both). Blue = blocks ours coded bi-level.")
            with gr.Row():
                err_base = gr.Image(label=f"error, {base_label}", interactive=False)
                err_ours = gr.Image(label=f"error, {ours_label}", interactive=False)
                decisions = gr.Image(label="blocks coded bi-level", interactive=False)
            for im in (err_base, err_ours, decisions):
                im.select(move_zoom, [state], [z_orig, z_base, z_ours])

        with gr.Accordion("Quality vs file size over all budgets (takes ~20 s)", open=False):
            curve_button = gr.Button("plot curve for this image")
            curve = gr.Plot()

        for im in (z_orig, full_base, full_ours):
            im.select(move_zoom, [state], [z_orig, z_base, z_ours])
        button.click(
            run, [image, target],
            [state, card, z_orig, z_base, z_ours, full_base, full_ours,
             err_base, err_ours, decisions, files, curve],
        )  # fmt: skip
        curve_button.click(plot, [image, state], [curve])
    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="demo", description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/experiment.toml")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)
    try:
        import gradio  # noqa: F401
    except ImportError:
        print("error: the demo needs gradio; run `uv sync --extra demo`", file=sys.stderr)
        return 2
    params: dict = {}
    if Path(args.config).exists():
        from evaluation.experiments import load_experiment_config

        params = load_experiment_config(args.config)["params"]
    synthetic = Path("data/synthetic/test")
    examples = [str(synthetic / f) for f in ("text_white_10px.png", "text_textured_08px.png")]
    examples += sorted(str(p) for p in Path("data/test").glob("*.png"))[:2]
    examples = [e for e in examples if Path(e).exists()]
    build_app(params, examples).launch(server_port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
