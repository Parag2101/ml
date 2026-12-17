"""Lexical coherence proxy; it is not a neural human-equivalent judgment."""
from __future__ import annotations

import re


def coherence_proxy(summary: str) -> float:
    sentences = [part for part in re.split(r"[.!?]+", str(summary)) if part.strip()]
    if len(sentences) <= 1:
        return 1.0
    overlap_counts = []
    for left, right in zip(sentences, sentences[1:]):
        left_terms = set(re.findall(r"[a-z0-9]+", left.casefold()))
        right_terms = set(re.findall(r"[a-z0-9]+", right.casefold()))
        overlap_counts.append(
            len(left_terms & right_terms) / max(len(left_terms | right_terms), 1)
        )
    return sum(overlap_counts) / len(overlap_counts)
