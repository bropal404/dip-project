# OWNER: Ujjwal
"""Tests for evaluation.ocr."""

import numpy as np
import pytest

from evaluation import ocr
from evaluation.ocr import character_error_rate


def test_cer_identical_zero():
    """CER('abc', 'abc') == 0"""
    assert character_error_rate("abc", "abc") == 0.0


def test_cer_known_value():
    """CER('abcd', 'abed') == 0.25"""
    assert character_error_rate("abcd", "abed") == 0.25


def test_cer_normalizes_whitespace_and_can_exceed_one():
    """whitespace is normalized; insertions can push CER above 1"""
    assert character_error_rate("a  b\nc", "a b c") == 0.0
    assert character_error_rate("a", "abcd") == 3.0


def test_cer_empty_reference_raises():
    """empty reference text is rejected"""
    with pytest.raises(ValueError):
        character_error_rate("  ", "x")


def test_ocr_degrades_gracefully(monkeypatch):
    """no tesseract -> ocr_available() False and ocr_text() None"""
    assert isinstance(ocr.ocr_available(), bool)
    monkeypatch.setattr(ocr, "ocr_available", lambda: False)
    assert ocr.ocr_text(np.zeros((4, 4, 3), np.uint8)) is None
