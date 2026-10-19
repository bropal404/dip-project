# OWNER: Ujjwal
"""Optional OCR evaluation (pytesseract). Reported as a task-level metric only."""

from __future__ import annotations

import numpy as np


def ocr_available() -> bool:
    """
    Input:  nothing.
    Output: True if pytesseract and the tesseract binary are both usable.
    """
    raise NotImplementedError


def ocr_text(rgb: np.ndarray) -> str | None:
    """
    Input:  rgb - uint8 (H, W, 3).
    Output: recognized text, or None if OCR is unavailable.
    """
    raise NotImplementedError


def character_error_rate(reference: str, hypothesis: str) -> float:
    """
    Input:  reference - ground-truth text; hypothesis - OCR output.
    Output: Levenshtein edit distance / len(reference) (whitespace-normalized), >= 0.
    """
    raise NotImplementedError
