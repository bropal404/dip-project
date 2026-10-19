# OWNER: Gopal
"""Parse and validate a .gu byte stream (layout defined in lib/format.py)."""

from __future__ import annotations

from dataclasses import dataclass

from lib.format import GuHeader


class GuFormatError(ValueError):
    """Raised for malformed or truncated .gu streams."""


@dataclass(frozen=True)
class ParsedGu:
    header: GuHeader
    side_info: bytes
    plane_payloads: list[bytes]


def parse_gu(data: bytes) -> ParsedGu:
    """
    Input:  data - full .gu file bytes.
    Output: ParsedGu with header, raw side-info bytes, and 1 or 3 plane payloads.
            Raise GuFormatError on bad magic/version, truncated sections, wrong plane count,
            or trailing garbage.
    """
    raise NotImplementedError
