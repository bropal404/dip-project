# OWNER: Gopal
"""Bit-level writer and reader used by the entropy coder and side-info packing.

Shared by encoder and decoder, so it lives in lib/.
"""

from __future__ import annotations


class BitWriter:
    """Accumulates bits MSB-first and emits bytes."""

    def __init__(self) -> None:
        """
        Input:  nothing.
        Output: an empty writer (internal byte buffer + partial-byte state).
        """
        raise NotImplementedError

    def write(self, value: int, n_bits: int) -> None:
        """
        Input:  value  - non-negative int that fits in n_bits.
                n_bits - number of bits to write (0..32).
        Output: none; appends the n_bits low bits of value, MSB first.
                Raise ValueError if value does not fit in n_bits.
        """
        raise NotImplementedError

    def to_bytes(self) -> bytes:
        """
        Input:  nothing.
        Output: all written bits as bytes; the last partial byte is padded with 1-bits
                (JPEG convention).
        """
        raise NotImplementedError


class BitReader:
    """Reads bits MSB-first from a byte string."""

    def __init__(self, data: bytes) -> None:
        """
        Input:  data - bytes to read from.
        Output: a reader positioned at bit 0.
        """
        raise NotImplementedError

    def read(self, n_bits: int) -> int:
        """
        Input:  n_bits - number of bits to read (0..32).
        Output: the bits as a non-negative int, MSB first.
                Raise EOFError if fewer than n_bits remain (truncated stream).
        """
        raise NotImplementedError

    def bits_remaining(self) -> int:
        """
        Input:  nothing.
        Output: number of unread bits.
        """
        raise NotImplementedError
