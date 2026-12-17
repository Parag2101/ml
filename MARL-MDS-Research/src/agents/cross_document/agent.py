"""A2 cross-document attention and evidence aggregation."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..hamilton_packing.encoder import SentenceEncoder
from .contradiction import contradiction_candidates
from .cross_attention import cross_document_attention
from .document_encoder import EvidenceDocumentEncoder
from .entity_alignment import extract_entities_and_facts
from .evidence_fusion import fuse_evidence
from .temporal_alignment import align_temporal_evidence


class CrossDocumentAggregationAgent:
    def __init__(self, encoder: SentenceEncoder | None = None, attention_temperature: float = 1.0) -> None:
        self.encoder = EvidenceDocumentEncoder(encoder)
        self.attention_temperature = attention_temperature

    def aggregate(self, packed: Mapping[str, Any]) -> dict[str, Any]:
        evidence = list(packed.get("selected_sentences", []))
        encoded = self.encoder.encode(evidence)
        document_ids = [str(item["document_id"]) for item in evidence]
        contextual, attention = cross_document_attention(
            encoded["embeddings"], document_ids, self.attention_temperature
        )
        fused = fuse_evidence(evidence, contextual, attention, encoded["positions"])
        extracted = extract_entities_and_facts(evidence)
        temporal = align_temporal_evidence(evidence)
        return {
            "fused_evidence": fused,
            "entities": extracted["entities"],
            "entity_facts": extracted["facts"],
            "temporal_representation": temporal,
            "contradiction_candidates": contradiction_candidates(evidence),
            "attention_matrix": attention.tolist(),
            "document_count": len(set(document_ids)),
            "evidence_count": len(evidence),
            "cluster_ground_truth": packed.get("cluster_ground_truth", False),
        }
