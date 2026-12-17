"""Dependency-free approximate readability: mean words per sentence."""
from __future__ import annotations

import re


def readability(summary: str) -> dict[str, float]:
    words = re.findall(r"\w+", str(summary))
    sentences = [part for part in re.split(r"[.!?]+", str(summary)) if part.strip()]
    mean_sentence_length = len(words) / max(len(sentences), 1)
    return {
        "mean_sentence_length_words": mean_sentence_length,
        "sentence_count": float(len(sentences)),
        "word_count": float(len(words)),
    }
