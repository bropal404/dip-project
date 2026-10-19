# OWNER: Ujjwal
"""Reproducible sweeps over image x configuration x quality."""

from __future__ import annotations

from pathlib import Path


def load_experiment_config(path: str | Path) -> dict:
    """
    Input:  path - TOML/JSON experiment config (image manifest, qualities, modes, filter flags,
            codec parameters).
    Output: dict with validated fields. Raise ValueError on missing/invalid fields.
    """
    raise NotImplementedError


def run_single(image_path: str | Path, config_name: str, quality: int, params: dict) -> dict:
    """
    Input:  image_path; config_name - "fixed" | "activity_only" | "adaptive_no_filters" |
            "full_pipeline"; quality; params - codec parameters.
            Build the codec config with CodecConfig.for_experiment(QuantMode(config_name),
            quality, **params) so filters follow the mode.
    Output: one result row: image, category, config, quality, total_bytes, side_info_bytes,
            bpp, side_info_fraction, psnr, ssim, blocking, cer (or None), encode_s, decode_s.
    """
    raise NotImplementedError


def run_sweep(config: dict, out_dir: str | Path) -> Path:
    """
    Input:  config - from load_experiment_config; out_dir - results directory.
    Output: path to results CSV. Also writes a run manifest (config, image list,
            package versions, git-free timestamp) next to it.
    """
    raise NotImplementedError
