"""Adjacent and whole-summary repetition ratios."""
from __future__ import annotations

import re


def redundancy_ratio(summary: str) -> float:
    sentences = [part.strip() for part in re.split(r"[.!?]+", str(summary)) if part.strip()]
    if len(sentences) < 2:
        return 0.0
    seen: set[str] = set()
    repeated = 0
    for sentence in sentences:
        normalized = " ".join(re.findall(r"\w+", sentence.casefold()))
        if normalized in seen:
            repeated += 1
        seen.add(normalized)
    return repeated / len(sentences)


def repetition_rate(summary: str) -> float:
    words = re.findall(r"\w+", str(summary).casefold())
    if not words:
        return 0.0
    unique = len(set(words))
    return 1.0 - unique / len(words)
