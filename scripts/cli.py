# OWNER: Gopal
"""Command-line interface for the .gu codec.

Usage:
    uv run python -m scripts.cli tobmp  photo.png photo.bmp
    uv run python -m scripts.cli encode photo.png photo.gu --quality 50 --mode adaptive
    uv run python -m scripts.cli encode photo.png photo.gu --target-bpp 0.5 \
        --side-info auto --directional
    uv run python -m scripts.cli decode photo.gu --show
    uv run python -m scripts.cli decode photo.gu -o photo_out.bmp --deblock --bilateral
    uv run python -m scripts.cli compare photo.bmp photo_out.bmp -o diff.png --show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lib.config import CodecConfig, QuantMode

_MODES = {
    "fixed": QuantMode.FIXED,
    "activity_only": QuantMode.ACTIVITY_ONLY,
    "adaptive": QuantMode.ADAPTIVE_NO_FILTERS,
}


def build_parser() -> argparse.ArgumentParser:
    """
    Input:  nothing.
    Output: parser with subcommands:
              tobmp  <src> <dst>
              encode <src> <dst.gu> [--quality Q | --target-bpp B]
                     --mode {fixed,activity_only,adaptive} [--side-info] [--directional] [--bilevel]
              decode <src.gu> [-o out.bmp] [--show] [--deblock] [--bilateral]
    """
    parser = argparse.ArgumentParser(prog="gu", description="Adaptive DCT codec (.gu files)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("tobmp", help="convert any image (incl. camera RAW) to a standardized 24-bit BMP")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.set_defaults(func=cmd_tobmp)

    p = sub.add_parser("encode", help="encode an image to .gu")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    rate = p.add_mutually_exclusive_group()
    rate.add_argument("--quality", type=int, default=None, help="IJG quality 1..100 (default 50)")
    rate.add_argument(
        "--target-bpp",
        type=float,
        default=None,
        help="choose the highest quality whose total size is <= this many bits per pixel",
    )
    p.add_argument("--mode", choices=sorted(_MODES), default="adaptive")
    p.add_argument(
        "--side-info",
        choices=["raw", "context", "auto"],
        default="raw",
        help="side-info coding: fixed-width, arithmetic-coded, or the smaller of both",
    )
    p.add_argument(
        "--directional", action="store_true", help="direction-aware EdgeText mask (adaptive)"
    )
    p.add_argument("--scale-formula", choices=["inverse", "literal", "tm5"], default="inverse")
    p.add_argument(
        "--bilevel", action="store_true", help="bi-level mode for text blocks (any mode)"
    )
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("decode", help="decode a .gu file")
    p.add_argument("src", type=Path)
    p.add_argument("-o", "--output", type=Path, help="write the decoded image as BMP")
    p.add_argument("--show", action="store_true", help="display with matplotlib")
    p.add_argument("--deblock", action="store_true", help="enable 8x8 deblocking filter")
    p.add_argument("--bilateral", action="store_true", help="bilateral filter on Texture blocks")
    p.add_argument("--upsample", choices=["nearest", "bilinear", "bicubic"], default="bilinear")
    p.set_defaults(func=cmd_decode)

    p = sub.add_parser(
        "compare",
        help="highlight in red how much a processed image differs from the original",
    )
    p.add_argument("original", type=Path)
    p.add_argument("processed", type=Path)
    p.add_argument("-o", "--output", type=Path, help="write the visualization (BMP/PNG)")
    p.add_argument("--show", action="store_true", help="display with matplotlib")
    p.add_argument(
        "--max-diff",
        type=float,
        default=None,
        help="Manhattan difference (1..765) that maps to full red; default: the largest "
        "difference in this pair. Use a fixed value to compare several pairs.",
    )
    p.set_defaults(func=cmd_compare)
    return parser


def cmd_tobmp(args: argparse.Namespace) -> int:
    """
    Input:  parsed args (src, dst).
    Output: exit code; calls encoder.io.to_bmp.
    """
    from encoder.io import to_bmp

    out = to_bmp(args.src, args.dst)
    print(f"wrote {out}")
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    """
    Input:  parsed args (src, dst, quality, mode).
    Output: exit code; encodes (fixed quality or rate control), writes dst, prints bytes, bpp,
            side-info fraction.
    """
    from encoder.io import load_image
    from encoder.pipeline import encode_image
    from encoder.ratecontrol import encode_to_target
    from evaluation.metrics import bpp, side_info_fraction
    from lib.format import unpack_header

    cfg = CodecConfig(
        quant_mode=_MODES[args.mode],
        quality=50 if args.quality is None else args.quality,
        side_info_coding=args.side_info,
        edge_directional=args.directional,
        scale_formula=args.scale_formula,
        bilevel=args.bilevel,
    )
    cfg.validate()
    rgb = load_image(args.src)
    if args.target_bpp is not None:
        result = encode_to_target(rgb, cfg, args.target_bpp)
        data, info = result.data, result.info
        print(f"rate control: quality {result.quality} ({result.n_encodes} encodes)")
    else:
        data, info = encode_image(rgb, cfg)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    args.dst.write_bytes(data)
    header, _ = unpack_header(data)
    total = int(info["total_bytes"])
    print(
        f"{args.src} -> {args.dst}: {header.width}x{header.height}, q{header.quality}, "
        f"{total} bytes, "
        f"{bpp(total, header.height, header.width):.3f} bpp, side info "
        f"{100 * side_info_fraction(int(info['side_info_bytes']), total):.1f}%"
    )
    return 0


def cmd_decode(args: argparse.Namespace) -> int:
    """
    Input:  parsed args (src, output, show, deblock, bilateral).
    Output: exit code; sets cfg.deblocking / cfg.bilateral_texture from the flags,
            calls decoder.pipeline.decode_file, then decoder.output.save_bmp
            and/or show_image. Error if neither -o nor --show is given.
    """
    from decoder.output import save_bmp, show_image
    from decoder.pipeline import decode_file

    if args.output is None and not args.show:
        raise ValueError("nothing to do: pass -o OUT.bmp and/or --show")
    cfg = CodecConfig(
        deblocking=args.deblock, bilateral_texture=args.bilateral, chroma_upsample=args.upsample
    )
    cfg.validate()
    rgb, info = decode_file(args.src, cfg)
    h = info["header"]
    print(
        f"decoded {args.src}: {h.width}x{h.height}, mode {h.quant_mode.name}, quality "
        f"{h.quality}, deblock={info['deblocking']}, bilateral={info['bilateral']}, "
        f"{info['decode_s']:.2f}s"
    )
    if args.bilateral and not info["bilateral"]:
        print("note: bilateral filter needs an ADAPTIVE stream; skipped", file=sys.stderr)
    if args.output is not None:
        print(f"wrote {save_bmp(rgb, args.output)}")
    if args.show:
        show_image(rgb, title=str(args.src))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """
    Input:  parsed args (original, processed, output, show, max_diff).
    Output: exit code; per-pixel Manhattan distance |dR|+|dG|+|dB| drawn in red over the
            grayscale original (evaluation.compare.highlight_diff), plus summary stats.
            Error if neither -o nor --show is given or the image sizes differ.
    """
    from decoder.output import save_bmp, show_image
    from encoder.io import load_image
    from evaluation.compare import highlight_diff

    if args.output is None and not args.show:
        raise ValueError("nothing to do: pass -o OUT and/or --show")
    original, processed = load_image(args.original), load_image(args.processed)
    image, st = highlight_diff(original, processed, args.max_diff)
    print(
        f"{args.original} vs {args.processed}: {original.shape[1]}x{original.shape[0]}, "
        f"changed {100 * st['changed_fraction']:.1f}% of pixels, mean diff "
        f"{st['mean_diff']:.2f}, max diff {st['max_diff']} (of 765), PSNR {st['psnr']:.2f} dB; "
        f"full red = {st['max_diff_used']:g}"
    )
    if args.output is not None:
        if args.output.suffix.lower() == ".bmp":
            save_bmp(image, args.output)
        else:
            from PIL import Image

            Image.fromarray(image).save(args.output)
        print(f"wrote {args.output}")
    if args.show:
        show_image(image, title="red = change vs original")
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - command-line args.
    Output: exit code from the selected subcommand; user-facing errors printed to stderr.
    """
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except NotImplementedError:
        print("error: this step is not implemented yet (see TODO.md)", file=sys.stderr)
        return 2
    except (OSError, ValueError, EOFError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
