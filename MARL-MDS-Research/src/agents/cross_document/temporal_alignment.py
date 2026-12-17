"""Normalize publication dates and order time-stamped evidence."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .document_encoder import parse_date


def align_temporal_evidence(evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    aligned = []
    for item in evidence:
        parsed = parse_date(item.get("date"))
        aligned.append({
            "document_id": item["document_id"],
            "sentence_id": item["sentence_id"],
            "source": item.get("source"),
            "headline": item.get("headline"),
            "publication_date": parsed.date().isoformat() if parsed else None,
            "text": item["text"],
        })
    ordered = sorted(aligned, key=lambda x: (x["publication_date"] or "9999-99-99", x["sentence_id"]))
    return {"items": aligned, "chronological_sentence_ids": [x["sentence_id"] for x in ordered]}
