# OWNER: Gopal
"""Parse and validate a .gu byte stream (layout defined in lib/format.py)."""

from __future__ import annotations

from dataclasses import dataclass

from lib.format import FLAG_BILEVEL, LENGTH, GuHeader, GuQuantMode, plane_sizes, unpack_header


class GuFormatError(ValueError):
    """Raised for malformed or truncated .gu streams."""


@dataclass(frozen=True)
class ParsedGu:
    header: GuHeader
    side_info: bytes
    plane_payloads: list[bytes]
    bilevel: bytes = b""  # BILEVEL section (empty unless the header has FLAG_BILEVEL)


def _section(data: bytes, pos: int, name: str) -> tuple[bytes, int]:
    """Read one u32-length-prefixed section starting at pos."""
    if pos + LENGTH.size > len(data):
        raise GuFormatError(f"truncated stream: missing {name} length")
    (n,) = LENGTH.unpack_from(data, pos)
    pos += LENGTH.size
    if pos + n > len(data):
        raise GuFormatError(f"truncated stream: {name} needs {n} bytes, {len(data) - pos} left")
    return data[pos : pos + n], pos + n


def parse_gu(data: bytes) -> ParsedGu:
    """
    Input:  data - full .gu file bytes.
    Output: ParsedGu with header, raw side-info bytes, and 1 or 3 plane payloads.
            Raise GuFormatError on bad magic/version, truncated sections, wrong plane count,
            side info present in FIXED mode (or missing otherwise), or trailing garbage.
    """
    data = bytes(data)
    try:
        header, pos = unpack_header(data)
    except EOFError as exc:
        raise GuFormatError(f"truncated header: {exc}") from exc
    except ValueError as exc:
        raise GuFormatError(f"invalid header: {exc}") from exc

    side_info, pos = _section(data, pos, "side info")
    if header.quant_mode == GuQuantMode.FIXED and side_info:
        raise GuFormatError("FIXED mode stream must not carry side info")
    if header.quant_mode != GuQuantMode.FIXED and not side_info:
        raise GuFormatError(f"{header.quant_mode.name} stream is missing side info")

    payloads = []
    for i in range(len(plane_sizes(header))):
        payload, pos = _section(data, pos, f"plane {i}")
        payloads.append(payload)
    bilevel = b""
    if header.flags & FLAG_BILEVEL:
        bilevel, pos = _section(data, pos, "bilevel")

    if pos != len(data):
        raise GuFormatError(f"{len(data) - pos} trailing bytes after last plane")
    return ParsedGu(
        header=header, side_info=side_info, plane_payloads=payloads, bilevel=bilevel
    )
