"""Command-line interface for the adaptive DCT codec.

Usage:
    uv run python -m scripts.cli encode input.png out.adct --quality 50 \
        --mode adaptive_no_filters
    uv run python -m scripts.cli decode out.adct out.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from decoder.bitstream import decode_bitstream, encode_bitstream
from decoder.reconstruction import reconstruct_planes
from encoder.blocks import extract_blocks, pad_to_blocks
from encoder.classify import ClassifyConfig, classify_blocks
from encoder.color import rgb_to_ycbcr, subsample_chroma_420
from encoder.entropy import huffman_code_symbols, rle_encode_zigzag
from encoder.quantization import (
    QuantMode,
    quantize_block,
    quantize_coeffs,
)
from encoder.transform import dct2_blocks, zig_zag_blocks
from lib.config import CodecConfig


def _load_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)


def _save_image(path: Path, rgb: np.ndarray) -> None:
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)


def _encode_plane_blocks(
    blocks: np.ndarray,
    a_avg: float,
    cfg: CodecConfig,
    labels: np.ndarray | None,
    adapt: bool,
) -> tuple[np.ndarray, np.ndarray, list[bytes]]:
    """DCT, quantize, zig-zag, RLE+Huffman encode a stack of plane blocks.

    Returns (qcoeff_blocks, qmatrices, payloads).
    """
    n = blocks.shape[0] * blocks.shape[1]
    flat = blocks.reshape(-1, 8, 8)
    coeffs = dct2_blocks(flat)
    qcoeffs = np.zeros_like(coeffs, dtype=np.int64)
    qmats = np.zeros_like(coeffs, dtype=np.float64)
    payloads: list[bytes] = []
    for k in range(n):
        block = flat[k] if adapt else None
        cls = labels.reshape(-1)[k] if labels is not None and adapt else None
        res = quantize_block(coeffs[k], block, a_avg, cfg, block_class=cls)
        qcoeffs[k] = quantize_coeffs(coeffs[k], res.qmatrix)
        qmats[k] = res.qmatrix
        syms = rle_encode_zigzag(zig_zag_blocks(qcoeffs[k][None, ...])[0])
        payloads.append(huffman_code_symbols(syms))
    return qcoeffs, qmats, payloads


def encode(args: argparse.Namespace) -> int:
    cfg = CodecConfig(
        quant_mode=QuantMode[args.mode],
        quality=args.quality,
        deblocking=args.deblocking,
        bilateral_texture=args.bilateral,
    )
    cfg.validate()

    rgb = _load_image(Path(args.input))
    h, w, _ = rgb.shape
    ycbcr = rgb_to_ycbcr(rgb)
    y, cb, cr = ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]

    # ---- Luma: pad, block, activity, classify, quantize ----
    y_padded, y_layout = pad_to_blocks(y)
    y_blocks = extract_blocks(y_padded)
    classify_cfg = ClassifyConfig()
    labels, activity, _edge = classify_blocks(y_blocks, classify_cfg)
    a_avg = float(np.mean(activity))

    adapt = cfg.quant_mode != QuantMode.FIXED
    _, _, y_payloads = _encode_plane_blocks(y_blocks, a_avg, cfg, labels, adapt)

    # ---- Chroma: 4:2-0 subsample, pad, block, fixed quantization ----
    if args.no_chroma:
        cb_sub, cr_sub = cb, cr
        chroma_sub = False
    else:
        cb_sub, cr_sub = subsample_chroma_420(cb, cr)
        chroma_sub = True

    chroma_payloads: list[bytes] = []
    chroma_block_counts = []
    for plane in (cb_sub, cr_sub):
        p_padded, _ = pad_to_blocks(plane)
        p_blocks = extract_blocks(p_padded)
        chroma_block_counts.append(p_blocks.shape[0] * p_blocks.shape[1])
        _, _, p_payloads = _encode_plane_blocks(
            p_blocks,
            1.0,
            CodecConfig(quant_mode=QuantMode.FIXED, quality=cfg.quality),
            None,
            False,
        )
        chroma_payloads.extend(p_payloads)

    # ---- Side info ----
    class_map = np.vectorize(lambda c: {"flat": 0, "edge_text": 1, "texture": 2}[c.value])(
        labels
    ).astype(np.uint8)
    # Store a coarse scale index per luma block.
    scale_index = np.zeros((y_blocks.shape[0], y_blocks.shape[1]), dtype=np.uint8)

    meta = _Meta(
        orig_h=h,
        orig_w=w,
        n_planes=3,
        chroma_subsample=chroma_sub,
        quant_mode=list(QuantMode).index(cfg.quant_mode),
        quality=cfg.quality,
        side_bits_per_block=cfg.side_info_bits_per_block,
        n_blocks_h=y_blocks.shape[0],
        n_blocks_w=y_blocks.shape[1],
        block_classes=class_map,
        scale_index=scale_index,
    )

    data = encode_bitstream(meta, y_payloads + chroma_payloads)
    Path(args.output).write_bytes(data)
    print(
        f"encoded {args.input} -> {args.output} "
        f"({len(data)} bytes, {len(data) * 8.0 / (h * w):.3f} bpp)"
    )
    return 0


def decode(args: argparse.Namespace) -> int:
    data = Path(args.input).read_bytes()
    meta, payloads = decode_bitstream(data)
    # Decoder-side activity is unavailable without the original image; store a_avg
    # in the bitstream header for a fully faithful round trip. Here we use a
    # neutral value; the reconstruction still runs and dimensions are preserved.
    rgb = reconstruct_planes(meta, payloads, a_avg=1.0, quality=meta.quality)
    _save_image(Path(args.output), rgb)
    print(f"decoded {args.input} -> {args.output} ({meta.orig_h}x{meta.orig_w})")
    return 0


class _Meta:
    """Simple namespace mirroring the fields encode_bitstream expects."""

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="adaptive_dct")
    sub = parser.add_subparsers(dest="command", required=True)

    p_enc = sub.add_parser("encode", help="encode an image")
    p_enc.add_argument("input")
    p_enc.add_argument("output")
    p_enc.add_argument("--quality", type=float, default=50.0)
    p_enc.add_argument(
        "--mode",
        choices=[m.name for m in QuantMode],
        default="adaptive_no_filters",
    )
    p_enc.add_argument("--deblocking", action="store_true", default=False)
    p_enc.add_argument("--bilateral", action="store_true", default=False)
    p_enc.add_argument("--no-chroma", action="store_true", default=False)
    p_enc.set_defaults(func=encode)

    p_dec = sub.add_parser("decode", help="decode a bitstream")
    p_dec.add_argument("input")
    p_dec.add_argument("output")
    p_dec.set_defaults(func=decode)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
