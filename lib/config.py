"""Shared configuration, constants, and data structures for the adaptive DCT codec.

Kept intentionally small: algorithm parameters, the JPEG luminance quantization
matrix, block class labels, and the quantization-mode enum. Nothing else lives here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BLOCK_SIZE: Final[int] = 8

# Standard JPEG luminance quantization matrix (quality 50 basis).
JPEG_LUMINANCE_QMATRIX: Final[np.ndarray] = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 74],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)

# Frequency mask: low/mid vs high frequency for an 8x8 block (zig-zag index).
# Positions 0..31 low/mid, 32..63 high frequency. Used by EdgeText constraint.
_LOW_MID_MASK: Final[np.ndarray] = np.array(
    [1 if k < 32 else 0 for k in range(64)], dtype=np.float64
).reshape(8, 8)

# Zig-zag order for an 8x8 block (row, col) pairs.
ZIG_ZAG_ORDER: Final[list[tuple[int, int]]] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (2, 0),
    (1, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (2, 1),
    (3, 0),
    (4, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 4),
    (0, 5),
    (1, 4),
    (2, 3),
    (3, 2),
    (4, 1),
    (5, 0),
    (6, 0),
    (5, 1),
    (4, 2),
    (3, 3),
    (2, 4),
    (1, 5),
    (0, 6),
    (0, 7),
    (1, 6),
    (2, 5),
    (3, 4),
    (4, 3),
    (5, 2),
    (6, 1),
    (7, 0),
    (7, 1),
    (6, 2),
    (5, 3),
    (4, 4),
    (3, 5),
    (2, 6),
    (1, 7),
    (2, 7),
    (3, 6),
    (4, 5),
    (5, 4),
    (6, 3),
    (7, 2),
    (7, 3),
    (6, 4),
    (5, 5),
    (4, 6),
    (3, 7),
    (4, 7),
    (5, 6),
    (6, 5),
    (7, 4),
    (7, 5),
    (6, 6),
    (5, 7),
    (6, 7),
    (7, 6),
    (7, 7),
]

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class BlockClass(Enum):
    """Structural class of a luma 8x8 block."""

    FLAT = "flat"
    EDGE_TEXT = "edge_text"
    TEXTURE = "texture"


class QuantMode(Enum):
    """Quantization configuration for baselines/ablations."""

    FIXED = "fixed"
    ACTIVITY_ONLY = "activity_only"
    ADAPTIVE_NO_FILTERS = "adaptive_no_filters"
    FULL_PIPELINE = "full_pipeline"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class CodecConfig:
    """Configuration shared by encoder, decoder, and evaluation."""

    # Quantization mode.
    quant_mode: QuantMode = QuantMode.ADAPTIVE_NO_FILTERS

    # Global quality scalar applied to the base JPEG matrix (0, 100].
    quality: float = 50.0

    # Activity scale: scale(B) = 2 * A_avg / (A(B) + A_avg), implemented
    # literally per the proposal (documented in AGENTS.md and lib/config).
    # Clamp to [scale_min, scale_max] for numerical stability.
    scale_min: float = 0.25
    scale_max: float = 4.0

    # Classification thresholds (tuned on calibration images, never test).
    flat_activity_max: float = 8.0
    texture_activity_min: float = 25.0
    edge_text_edge_density_min: float = 0.10

    # Structural-class constraints.
    flat_scale_cap: float = 1.0  # Flat: scale must be <= 1
    edge_text_high_freq_preserve: bool = True  # EdgeText: keep high freqs
    texture_full_matrix: bool = True  # Texture: scale full matrix

    # Reconstruction filters (independently switchable).
    deblocking: bool = False
    bilateral_texture: bool = False

    # Chroma subsampling 4:2:0.
    chroma_subsample: bool = True

    # Side information: bits per block to record class + scale index.
    side_info_bits_per_block: float = 4.0

    def validate(self) -> None:
        if not (0.0 < self.quality <= 100.0):
            raise ValueError(f"quality must be in (0, 100], got {self.quality}")
        if not (0.0 < self.scale_min <= self.scale_max):
            raise ValueError("require 0 < scale_min <= scale_max")
        if self.flat_scale_cap <= 0:
            raise ValueError("flat_scale_cap must be positive")
