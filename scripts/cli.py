# OWNER: Gopal
"""Command-line interface for the .gu codec.

Usage:
    uv run python -m scripts.cli tobmp  photo.png photo.bmp
    uv run python -m scripts.cli encode photo.png photo.gu --quality 50 --mode adaptive
    uv run python -m scripts.cli decode photo.gu --show
    uv run python -m scripts.cli decode photo.gu -o photo_out.bmp --deblock --bilateral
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
              encode <src> <dst.gu> --quality --mode {fixed,activity_only,adaptive}
              decode <src.gu> [-o out.bmp] [--show] [--deblock] [--bilateral]
    """
    parser = argparse.ArgumentParser(prog="gu", description="Adaptive DCT codec (.gu files)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("tobmp", help="convert any image to a standardized 24-bit BMP")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.set_defaults(func=cmd_tobmp)

    p = sub.add_parser("encode", help="encode an image to .gu")
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--quality", type=int, default=50, help="IJG quality 1..100 (default 50)")
    p.add_argument("--mode", choices=sorted(_MODES), default="adaptive")
    p.set_defaults(func=cmd_encode)

    p = sub.add_parser("decode", help="decode a .gu file")
    p.add_argument("src", type=Path)
    p.add_argument("-o", "--output", type=Path, help="write the decoded image as BMP")
    p.add_argument("--show", action="store_true", help="display with matplotlib")
    p.add_argument("--deblock", action="store_true", help="enable 8x8 deblocking filter")
    p.add_argument("--bilateral", action="store_true", help="bilateral filter on Texture blocks")
    p.add_argument("--upsample", choices=["nearest", "bilinear", "bicubic"], default="bilinear")
    p.set_defaults(func=cmd_decode)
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
    Output: exit code; calls encoder.pipeline.encode_file and prints bytes, bpp,
            side-info fraction.
    """
    from encoder.pipeline import encode_file
    from evaluation.metrics import bpp, side_info_fraction
    from lib.format import unpack_header

    cfg = CodecConfig(quant_mode=_MODES[args.mode], quality=args.quality)
    cfg.validate()
    info = encode_file(args.src, args.dst, cfg)
    header, _ = unpack_header(Path(args.dst).read_bytes())
    total = int(info["total_bytes"])
    print(
        f"{args.src} -> {args.dst}: {header.width}x{header.height}, {total} bytes, "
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
