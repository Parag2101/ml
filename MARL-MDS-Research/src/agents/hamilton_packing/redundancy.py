"""Semantic redundancy and evidence coverage helpers."""
from __future__ import annotations

import numpy as np


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def coverage_fraction(selected: np.ndarray, all_embeddings: np.ndarray,
                      threshold: float = 0.72) -> float:
    if all_embeddings.shape[0] == 0:
        return 0.0
    if selected.shape[0] == 0:
        return 0.0
    selected_norm = selected / np.maximum(np.linalg.norm(selected, axis=1, keepdims=True), 1e-12)
    all_norm = all_embeddings / np.maximum(np.linalg.norm(all_embeddings, axis=1, keepdims=True), 1e-12)
    return float((np.max(all_norm @ selected_norm.T, axis=1) >= threshold).mean())
