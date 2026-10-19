# OWNER: Ujjwal
"""Threshold calibration on data/calibration/ only (never data/test/).

Usage: uv run python -m scripts.calibrate data/calibration --out results/calibration.json
"""

from __future__ import annotations

import sys
from pathlib import Path


def collect_features(image_dir: str | Path) -> dict:
    """
    Input:  image_dir - calibration image folder.
    Output: {"activity": 1-D array of all block activities, "edge_density": 1-D array,
             "image": list of source image names per block}.
    """
    raise NotImplementedError


def propose_thresholds(features: dict) -> dict:
    """
    Input:  features - from collect_features.
    Output: {"flat_activity_max": float, "edge_text_edge_density_min": float, ...}
            with the method used (e.g. Otsu on log-activity) recorded in the dict.
    """
    raise NotImplementedError


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - command-line args (image dir, --out path).
    Output: exit code 0; writes thresholds JSON and feature histograms.
    """
    raise NotImplementedError


if __name__ == "__main__":
    sys.exit(main())
