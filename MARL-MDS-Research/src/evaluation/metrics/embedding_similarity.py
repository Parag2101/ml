"""Sentence-embedding cosine similarity adapter."""
from __future__ import annotations

import importlib.util
import math


def cosine(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Vectors must be non-empty and have equal dimensions.")
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def embedding_similarity(predictions: list[str], references: list[str],
                         model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
                         ) -> dict[str, object] | None:
    if len(predictions) != len(references) or not predictions:
        raise ValueError("Predictions and references must be non-empty and aligned.")
    if importlib.util.find_spec("sentence_transformers") is None:
        return None
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    candidate = model.encode(predictions, normalize_embeddings=True)
    target = model.encode(references, normalize_embeddings=True)
    import numpy as np
    scores = np.sum(candidate * target, axis=1)
    return {"mean_cosine": float(scores.mean()), "model_name": model_name, "status": "measured"}
