# OWNER: Gopal
"""Bit-level writer and reader used by the entropy coder and side-info packing.

Shared by encoder and decoder, so it lives in lib/. Bits are MSB-first; the last
partial byte is padded with 1-bits (JPEG convention). No JPEG byte stuffing: the
.gu container carries explicit section lengths instead of markers.
"""

from __future__ import annotations

_MAX_BITS = 32


def _check_width(n_bits: int) -> None:
    if not (0 <= n_bits <= _MAX_BITS):
        raise ValueError(f"n_bits must be in [0, {_MAX_BITS}], got {n_bits}")


class BitWriter:
    """Accumulates bits MSB-first and emits bytes."""

    def __init__(self) -> None:
        """
        Input:  nothing.
        Output: an empty writer (internal byte buffer + partial-byte state).
        """
        self._buf = bytearray()
        self._acc = 0  # pending bits, right-aligned
        self._n = 0  # number of pending bits (< 8 between calls)
        self._total = 0

    def write(self, value: int, n_bits: int) -> None:
        """
        Input:  value  - non-negative int that fits in n_bits.
                n_bits - number of bits to write (0..32).
        Output: none; appends the n_bits low bits of value, MSB first.
                Raise ValueError if value does not fit in n_bits.
        """
        _check_width(n_bits)
        if value < 0 or value >> n_bits:
            raise ValueError(f"value {value} does not fit in {n_bits} bits")
        self._acc = (self._acc << n_bits) | value
        self._n += n_bits
        self._total += n_bits
        while self._n >= 8:
            self._n -= 8
            self._buf.append((self._acc >> self._n) & 0xFF)
        self._acc &= (1 << self._n) - 1

    @property
    def bit_length(self) -> int:
        """Number of bits written so far (before padding)."""
        return self._total

    def to_bytes(self) -> bytes:
        """
        Input:  nothing.
        Output: all written bits as bytes; the last partial byte is padded with 1-bits
                (JPEG convention).
        """
        if self._n == 0:
            return bytes(self._buf)
        pad = 8 - self._n
        last = ((self._acc << pad) | ((1 << pad) - 1)) & 0xFF
        return bytes(self._buf) + bytes([last])


class BitReader:
    """Reads bits MSB-first from a byte string."""

    def __init__(self, data: bytes) -> None:
        """
        Input:  data - bytes to read from.
        Output: a reader positioned at bit 0.
        """
        self._data = bytes(data)
        self._pos = 0
        self._total = len(self._data) * 8

    def _raw(self, pos: int, n_bits: int) -> int:
        start = pos >> 3
        end = (pos + n_bits + 7) >> 3
        chunk = int.from_bytes(self._data[start:end], "big")
        return (chunk >> (end * 8 - pos - n_bits)) & ((1 << n_bits) - 1)

    def read(self, n_bits: int) -> int:
        """
        Input:  n_bits - number of bits to read (0..32).
        Output: the bits as a non-negative int, MSB first.
                Raise EOFError if fewer than n_bits remain (truncated stream).
        """
        _check_width(n_bits)
        if n_bits > self._total - self._pos:
            raise EOFError(f"need {n_bits} bits, {self._total - self._pos} remain")
        value = self._raw(self._pos, n_bits)
        self._pos += n_bits
        return value

    def peek(self, n_bits: int) -> int:
        """Next n_bits without consuming them; bits past the end read as 1 (padding)."""
        _check_width(n_bits)
        take = min(n_bits, self._total - self._pos)
        value = self._raw(self._pos, take) if take > 0 else 0
        pad = n_bits - take
        return (value << pad) | ((1 << pad) - 1)

    def skip(self, n_bits: int) -> None:
        """Consume n_bits. Raise EOFError if fewer remain."""
        if n_bits < 0 or n_bits > self._total - self._pos:
            raise EOFError(f"cannot skip {n_bits} bits, {self._total - self._pos} remain")
        self._pos += n_bits

    def bits_remaining(self) -> int:
        """
        Input:  nothing.
        Output: number of unread bits.
        """
        return self._total - self._pos
