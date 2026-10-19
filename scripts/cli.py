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


def build_parser() -> argparse.ArgumentParser:
    """
    Input:  nothing.
    Output: parser with subcommands:
              tobmp  <src> <dst>
              encode <src> <dst.gu> --quality --mode {fixed,activity_only,adaptive}
              decode <src.gu> [-o out.bmp] [--show] [--deblock] [--bilateral]
    """
    raise NotImplementedError


def cmd_tobmp(args: argparse.Namespace) -> int:
    """
    Input:  parsed args (src, dst).
    Output: exit code; calls encoder.io.to_bmp.
    """
    raise NotImplementedError


def cmd_encode(args: argparse.Namespace) -> int:
    """
    Input:  parsed args (src, dst, quality, mode).
    Output: exit code; calls encoder.pipeline.encode_file and prints bytes, bpp,
            side-info fraction.
    """
    raise NotImplementedError


def cmd_decode(args: argparse.Namespace) -> int:
    """
    Input:  parsed args (src, output, show, deblock, bilateral).
    Output: exit code; sets cfg.deblocking / cfg.bilateral_texture from the flags,
            calls decoder.pipeline.decode_file, then decoder.output.save_bmp
            and/or show_image. Error if neither -o nor --show is given.
    """
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - command-line args.
    Output: exit code from the selected subcommand; user-facing errors printed to stderr.
    """
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
