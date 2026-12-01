# OWNER: Gopal
"""Adaptive binary-output arithmetic coder (integer, deterministic) for side information.

Classic Witten-Neal-Cleary (1987) coder with 32-bit registers and "bits to follow"
carry handling. Models are adaptive frequency tables: every symbol starts with count 1,
each coded symbol adds _INCREMENT, and counts are halved (kept >= 1) when the total
exceeds _MAX_TOTAL. Encoder and decoder update models identically, so no tables are
transmitted.

Why arithmetic and not Huffman: side-info alphabets are tiny (3 classes, 3 directions),
and Huffman cannot spend less than 1 bit per symbol. Arithmetic coding can, which matters
for large uniform regions (e.g. a sky that is all Flat).

Stream validation: the decoder knows how many bits the encoder emitted once all symbols
are decoded (renormalization shifts + 2 termination bits), so it checks that the stream
length is exactly ceil(bits / 8). A truncated or padded stream raises ValueError.
"""

from __future__ import annotations

from typing import Final

_PRECISION: Final[int] = 32
_TOP: Final[int] = (1 << _PRECISION) - 1
_HALF: Final[int] = 1 << (_PRECISION - 1)
_QUARTER: Final[int] = 1 << (_PRECISION - 2)
_MAX_TOTAL: Final[int] = 1 << 16  # must stay well below _QUARTER
_INCREMENT: Final[int] = 24


class AdaptiveModel:
    """Adaptive frequency table over symbols 0..n_symbols-1."""

    def __init__(self, n_symbols: int) -> None:
        """
        Input:  n_symbols - alphabet size (1..4096).
        Output: a model with every count = 1.
        """
        if not (1 <= n_symbols <= 4096):
            raise ValueError(f"n_symbols must be in [1, 4096], got {n_symbols}")
        self.counts = [1] * n_symbols
        self.total = n_symbols

    def interval(self, symbol: int) -> tuple[int, int]:
        """Cumulative (low, high) count of symbol."""
        if not (0 <= symbol < len(self.counts)):
            raise ValueError(f"symbol {symbol} outside alphabet of {len(self.counts)}")
        low = sum(self.counts[:symbol])
        return low, low + self.counts[symbol]

    def find(self, target: int) -> tuple[int, int, int]:
        """Symbol whose cumulative interval contains target, as (symbol, low, high)."""
        low = 0
        for symbol, count in enumerate(self.counts):
            if target < low + count:
                return symbol, low, low + count
            low += count
        raise ValueError("target outside model total")  # unreachable for valid streams

    def update(self, symbol: int) -> None:
        """Count one occurrence of symbol (rescale when the total gets too large)."""
        self.counts[symbol] += _INCREMENT
        self.total += _INCREMENT
        if self.total > _MAX_TOTAL:
            self.counts = [max(1, c >> 1) for c in self.counts]
            self.total = sum(self.counts)


class ArithmeticEncoder:
    """Encodes symbols against AdaptiveModels into a byte string."""

    def __init__(self) -> None:
        self._low = 0
        self._high = _TOP
        self._pending = 0
        self._bits: list[int] = []

    @property
    def bit_count(self) -> int:
        """Bits produced so far, counting pending carry bits (for bit accounting only)."""
        return len(self._bits) + self._pending

    def _emit(self, bit: int) -> None:
        self._bits.append(bit)
        self._bits.extend([1 - bit] * self._pending)
        self._pending = 0

    def encode(self, symbol: int, model: AdaptiveModel) -> None:
        """
        Input:  symbol - in model's alphabet; model - updated after coding.
        Output: none.
        """
        cum_low, cum_high = model.interval(symbol)
        rng = self._high - self._low + 1
        self._high = self._low + rng * cum_high // model.total - 1
        self._low = self._low + rng * cum_low // model.total
        while True:
            if self._high < _HALF:
                self._emit(0)
            elif self._low >= _HALF:
                self._emit(1)
                self._low -= _HALF
                self._high -= _HALF
            elif self._low >= _QUARTER and self._high < 3 * _QUARTER:
                self._pending += 1
                self._low -= _QUARTER
                self._high -= _QUARTER
            else:
                break
            self._low <<= 1
            self._high = (self._high << 1) | 1
        model.update(symbol)

    def finish(self) -> bytes:
        """
        Output: the coded bytes (two termination bits, then zero-padded to a byte).
                The encoder must not be used afterwards.
        """
        self._pending += 1
        self._emit(0 if self._low < _QUARTER else 1)
        bits = self._bits + [0] * (-len(self._bits) % 8)
        out = bytearray()
        for i in range(0, len(bits), 8):
            byte = 0
            for b in bits[i : i + 8]:
                byte = (byte << 1) | b
            out.append(byte)
        return bytes(out)


class ArithmeticDecoder:
    """Decodes symbols produced by ArithmeticEncoder."""

    def __init__(self, data: bytes) -> None:
        self._data = bytes(data)
        self._n_bits = 8 * len(self._data)
        self._pos = 0
        self._shifts = 0
        self._low = 0
        self._high = _TOP
        self._value = 0
        for _ in range(_PRECISION):
            self._value = (self._value << 1) | self._next_bit()

    def _next_bit(self) -> int:
        pos = self._pos
        self._pos += 1
        if pos >= self._n_bits:
            return 0  # past the end: the encoder's zero padding
        return (self._data[pos >> 3] >> (7 - (pos & 7))) & 1

    def decode(self, model: AdaptiveModel) -> int:
        """
        Input:  model - same model state the encoder used; updated after decoding.
        Output: the decoded symbol.
        """
        rng = self._high - self._low + 1
        target = ((self._value - self._low + 1) * model.total - 1) // rng
        if not (0 <= target < model.total):
            raise ValueError("corrupt arithmetic-coded data")
        symbol, cum_low, cum_high = model.find(target)
        self._high = self._low + rng * cum_high // model.total - 1
        self._low = self._low + rng * cum_low // model.total
        while True:
            if self._high < _HALF:
                pass
            elif self._low >= _HALF:
                self._low -= _HALF
                self._high -= _HALF
                self._value -= _HALF
            elif self._low >= _QUARTER and self._high < 3 * _QUARTER:
                self._low -= _QUARTER
                self._high -= _QUARTER
                self._value -= _QUARTER
            else:
                break
            self._low <<= 1
            self._high = (self._high << 1) | 1
            self._value = (self._value << 1) | self._next_bit()
            self._shifts += 1
        model.update(symbol)
        return symbol

    def check_end(self) -> None:
        """
        Raise ValueError unless the stream length matches what the encoder would have
        produced for the symbols decoded so far (detects truncation and trailing bytes).
        """
        expected = -(-(self._shifts + 2) // 8)
        if len(self._data) != expected:
            raise ValueError(
                f"arithmetic-coded section is {len(self._data)} bytes, expected {expected}"
            )
