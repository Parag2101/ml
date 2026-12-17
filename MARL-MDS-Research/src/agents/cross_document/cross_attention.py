"""Scaled dot-product cross-document evidence attention."""
from __future__ import annotations

import numpy as np


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - np.max(values, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(exp.sum(axis=axis, keepdims=True), 1e-12)


def cross_document_attention(embeddings: np.ndarray, document_ids: list[str],
                             temperature: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Attend to evidence from other documents; single-document input is identity.

    A(i,j) = softmax_j(cos(q_i, k_j) / temperature), masked when
    doc(i) == doc(j). If no cross-document key exists for a row, use its own vector.
    """
    count, width = embeddings.shape
    if len(document_ids) != count:
        raise ValueError("document_ids length must match embedding rows")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if count == 0:
        return embeddings.copy(), np.zeros((0, 0), dtype=np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    normalized = embeddings / np.maximum(norms, 1e-12)
    logits = normalized @ normalized.T / temperature
    mask = np.asarray([[document_ids[i] != document_ids[j] for j in range(count)]
                       for i in range(count)])
    weights = np.zeros_like(logits, dtype=np.float32)
    for i in range(count):
        if mask[i].any():
            row_logits = np.where(mask[i], logits[i], -1e9)
            weights[i] = _softmax(row_logits)
        else:
            weights[i, i] = 1.0
    contextual = weights @ embeddings
    return contextual.astype(np.float32), weights.astype(np.float32)
