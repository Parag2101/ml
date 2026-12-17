"""Sentence-level importance and information-value scoring."""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np


_NUMBER = re.compile(r"(?<!\w)(?:[$€£₹]\s*)?\d[\d,.%/-]*(?:\s*(?:million|billion|crore|lakh|years?|days?))?", re.I)
_ENTITY = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b")


def salience_scores(sentences: Sequence[str], embeddings: np.ndarray) -> np.ndarray:
    """Blend cluster centrality, salient lead position, and factual-token density."""
    count = len(sentences)
    if not count:
        return np.zeros(0, dtype=np.float32)
    if embeddings.shape[0] != count:
        raise ValueError("embedding count must match sentence count")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.maximum(norms, 1e-12)
    centrality = np.maximum(normalized @ normalized.mean(axis=0), 0.0)
    maximum = float(centrality.max())
    if maximum:
        centrality /= maximum
    position = np.asarray([1.0 / (1.0 + i / max(count, 1)) for i in range(count)])
    factuality = np.asarray([
        min(1.0, 0.35 * len(_NUMBER.findall(text)) + 0.2 * len(_ENTITY.findall(text)))
        for text in sentences
    ])
    if factuality.max():
        factuality /= factuality.max()
    scores = 0.60 * centrality + 0.20 * position + 0.20 * factuality
    return scores.astype(np.float32)
