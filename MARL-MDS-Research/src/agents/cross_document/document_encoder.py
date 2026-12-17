"""Encode evidence sentences and attach document/time position features."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np

from ..hamilton_packing.encoder import HashingSentenceEncoder, SentenceEncoder


def parse_date(value: object) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    for form in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(text, form)
        except ValueError:
            pass
    return None


class EvidenceDocumentEncoder:
    """Encoder facade; transformer/sentence encoder can be injected by callers."""

    def __init__(self, encoder: SentenceEncoder | None = None) -> None:
        self.encoder = encoder or HashingSentenceEncoder()

    def encode(self, evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        texts = [str(item["text"]) for item in evidence]
        vectors = self.encoder.encode(texts)
        count = len(evidence)
        positions = np.zeros((count, 2), dtype=np.float32)
        dates = []
        parsed = [parse_date(item.get("date")) for item in evidence]
        valid = [value for value in parsed if value is not None]
        minimum = min(valid) if valid else None
        span = max((value - minimum).days for value in valid) if minimum and valid else 0
        for i, value in enumerate(parsed):
            positions[i, 0] = i / max(count - 1, 1)
            if value and minimum:
                positions[i, 1] = (value - minimum).days / max(span, 1)
            dates.append(value.date().isoformat() if value else None)
        # Position values are explicitly included in the contextual feature vector,
        # while also retained separately for inspection.
        contextual_vectors = np.concatenate((vectors, positions * 0.1), axis=1)
        return {
            "embeddings": contextual_vectors,
            "positions": positions,
            "normalized_dates": dates,
        }
