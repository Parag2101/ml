"""Fuse attended sentence features while retaining claim-to-source provenance."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def fuse_evidence(evidence: Sequence[Mapping[str, Any]], contextual: np.ndarray,
                  attention: np.ndarray, positions: np.ndarray) -> dict[str, Any]:
    if len(evidence) != contextual.shape[0] or len(evidence) != len(positions):
        raise ValueError("evidence, contextual embeddings, and positions must align")
    items = []
    for index, item in enumerate(evidence):
        links = [
            {"sentence_id": evidence[j]["sentence_id"], "weight": float(attention[index, j])}
            for j in range(len(evidence)) if attention[index, j] > 0
        ]
        items.append({
            "sentence_id": item["sentence_id"],
            "document_id": item["document_id"],
            "source": item.get("source"),
            "date": item.get("date"),
            "headline": item.get("headline"),
            "text": item["text"],
            "context_embedding": contextual[index].tolist(),
            "position": positions[index].tolist(),
            "attention_links": links,
        })
    pooled = contextual.mean(axis=0).tolist() if len(evidence) else []
    return {"items": items, "pooled_context_embedding": pooled,
            "source_provenance": [
                {"sentence_id": e["sentence_id"], "document_id": e["document_id"],
                 "source": e.get("source"), "date": e.get("date")}
                for e in evidence
            ]}
