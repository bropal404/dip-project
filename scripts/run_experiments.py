# OWNER: Ujjwal
"""Reproduce all reported results from one config file.

Usage: uv run python -m scripts.run_experiments configs/experiment.toml --out results/
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - config path and --out directory.
    Output: exit code 0; runs evaluation.experiments.run_sweep then evaluation.plots
            (RD curves, class maps, crops) into the output directory.
    """
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
