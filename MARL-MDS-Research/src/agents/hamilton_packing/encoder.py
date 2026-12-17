"""Sentence encoders with an offline lexical fallback and optional pretrained encoder."""
from __future__ import annotations

import hashlib
import re
from typing import List, Protocol, Sequence

import numpy as np


class SentenceEncoder(Protocol):
    def encode(self, sentences: Sequence[str]) -> np.ndarray: ...


class HashingSentenceEncoder:
    """Deterministic signed feature hashing for offline tests and fallback use.

    This is not a pretrained semantic encoder and should not be described as one.
    """

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions < 16:
            raise ValueError("dimensions must be at least 16")
        self.dimensions = dimensions

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(sentences), self.dimensions), dtype=np.float32)
        for row, sentence in enumerate(sentences):
            tokens = re.findall(r"[\w$%.-]+", sentence.lower(), flags=re.UNICODE)
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                index = int.from_bytes(digest[:4], "little") % self.dimensions
                sign = 1.0 if digest[4] & 1 else -1.0
                vectors[row, index] += sign
            norm = np.linalg.norm(vectors[row])
            if norm:
                vectors[row] /= norm
        return vectors


class PretrainedSentenceEncoder:
    """Sentence-Transformers adapter, loaded only when explicitly selected."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 device: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Install the optional 'sentence-transformers' dependency to use the pretrained encoder."
            ) from exc
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        if not sentences:
            return np.zeros((0, 0), dtype=np.float32)
        return np.asarray(
            self.model.encode(list(sentences), convert_to_numpy=True, normalize_embeddings=True),
            dtype=np.float32,
        )
