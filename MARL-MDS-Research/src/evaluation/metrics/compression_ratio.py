"""Input-summary compression and reference-length deviation."""
from __future__ import annotations

import re


def words(text: str) -> list[str]:
    return re.findall(r"\w+", str(text))


def compression_ratio(source: str, summary: str) -> float:
    source_count = len(words(source))
    if not source_count:
        return 0.0
    return len(words(summary)) / source_count


def length_deviation(summary: str, reference: str) -> int:
    return len(words(summary)) - len(words(reference))
