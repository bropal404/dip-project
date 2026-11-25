# OWNER: Gopal
"""Interactive demo: compare fixed vs adaptive .gu coding at a matched bitrate.

Usage:
    uv sync --extra demo
    uv run python -m scripts.demo [--config configs/experiment.toml] [--port 7860]

Pick or upload an image, set a target bpp and toggle the extensions. Both codecs are
rate-controlled to the same target (encoder.ratecontrol), so the panels are a fair
side-by-side. Readouts: achieved bpp, quality chosen, Y-PSNR, SSIM, side-info share.
Codec thresholds come from the [codec] table of the experiment config (calibrated values).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from decoder.pipeline import decode_gu
from encoder.ratecontrol import encode_to_target
from evaluation.metrics import ssim, y_psnr
from lib.config import BLOCK_SIZE, BlockClass, CodecConfig, EdgeDirection, QuantMode

_CLASS_RGB = {
    BlockClass.FLAT: (42, 120, 214),
    BlockClass.EDGE_TEXT: (235, 104, 52),
    BlockClass.TEXTURE: (27, 175, 122),
}
_DIRECTION_RGB = {EdgeDirection.HORIZONTAL: (42, 120, 214), EdgeDirection.VERTICAL: (235, 104, 52)}


def overlay(rgb: np.ndarray, class_map: np.ndarray, direction_map: np.ndarray | None) -> np.ndarray:
    """Blend class colours (or EdgeText direction colours when given) over the image."""
    h, w = rgb.shape[:2]
    colors = np.zeros((*class_map.shape, 3))
    alpha = np.full(class_map.shape, 0.4)
    for cls, c in _CLASS_RGB.items():
        colors[class_map == cls] = c
    if direction_map is not None:
        alpha[:] = 0.0
        for d, c in _DIRECTION_RGB.items():
            colors[direction_map == d] = c
            alpha[direction_map == d] = 0.55
    up = np.repeat(np.repeat(colors, BLOCK_SIZE, 0), BLOCK_SIZE, 1)[:h, :w]
    a = np.repeat(np.repeat(alpha, BLOCK_SIZE, 0), BLOCK_SIZE, 1)[:h, :w, None]
    return np.clip(rgb * (1 - a) + up * a, 0, 255).astype(np.uint8)


def compress(
    rgb: np.ndarray,
    target_bpp: float,
    context: bool,
    directional: bool,
    filters: bool,
    params: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Output: (fixed decode, adaptive decode, overlay, markdown readout) at matched bitrate.
    Raise ValueError if the target is below the smallest achievable rate.
    """
    rgb = np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)
    rows = []
    outputs = {}
    adaptive_mode = QuantMode.FULL_PIPELINE if filters else QuantMode.ADAPTIVE_NO_FILTERS
    adaptive_params = {
        **params,
        "side_info_coding": "auto" if context else "raw",
        "edge_directional": directional,
    }
    for label, mode, p in (("fixed", QuantMode.FIXED, params),
                           ("adaptive", adaptive_mode, adaptive_params)):  # fmt: skip
        cfg = CodecConfig.for_experiment(mode, 50, **p)
        rc = encode_to_target(rgb, cfg, target_bpp)
        cfg = CodecConfig.for_experiment(mode, rc.quality, **p)
        decoded, _ = decode_gu(rc.data, cfg)
        outputs[label] = (decoded, rc)
        side = 100 * rc.info["side_info_bytes"] / rc.info["total_bytes"]
        rows.append(
            f"| {label} | {rc.bpp:.3f} | {rc.quality} | {y_psnr(rgb, decoded):.2f} | "
            f"{ssim(rgb, decoded):.4f} | {side:.1f}% |"
        )
    info = outputs["adaptive"][1].info
    over = overlay(rgb, info["class_map"], info["direction_map"] if directional else None)
    table = (
        "| codec | bpp | quality | Y-PSNR (dB) | SSIM | side info |\n|---|---|---|---|---|---|\n"
        + "\n".join(rows)
    )
    return outputs["fixed"][0], outputs["adaptive"][0], over, table


def build_app(params: dict, examples: list[str]):
    import gradio as gr

    from encoder.io import load_image

    def run(path, target, context, directional, filters):
        if path is None:
            raise gr.Error("choose or upload an image first")
        try:
            return compress(load_image(path), target, context, directional, filters, params)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title="Adaptive DCT codec (.gu)") as app:
        gr.Markdown(
            "## Adaptive DCT codec: fixed vs adaptive at the same bitrate\n"
            "Both images are rate-controlled to the target bpp (total file size, side info "
            "included). The overlay shows block classes (blue Flat, orange EdgeText, aqua "
            "Texture), or EdgeText directions when the directional mask is on."
        )
        with gr.Row():
            image = gr.Image(type="filepath", label="input image")
            with gr.Column():
                target = gr.Slider(0.1, 3.0, value=0.5, step=0.05, label="target bits per pixel")
                context = gr.Checkbox(True, label="context-coded side info")
                directional = gr.Checkbox(True, label="direction-aware EdgeText mask")
                filters = gr.Checkbox(False, label="post-filters (deblocking + bilateral)")
                button = gr.Button("compress", variant="primary")
                readout = gr.Markdown()
        if examples:
            gr.Examples(examples, inputs=image)
        with gr.Row():
            fixed = gr.Image(label="fixed quantization")
            adaptive = gr.Image(label="adaptive")
            classes = gr.Image(label="adaptive: class / direction map")
        button.click(run, [image, target, context, directional, filters],
                     [fixed, adaptive, classes, readout])  # fmt: skip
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
    examples = sorted(str(p) for p in Path("data/test").glob("*.png"))[:4]
    examples += sorted(str(p) for p in Path("data/synthetic/test").glob("*.png"))[:2]
    build_app(params, examples).launch(server_port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
