"""A1 evidence packer preserving sentence/document/source provenance."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Mapping, Sequence

import numpy as np

from .encoder import HashingSentenceEncoder, SentenceEncoder
from .redundancy import cosine_similarity, coverage_fraction
from .salience import salience_scores
from .selection_policy import GreedyBudgetPolicy, PackingPolicy

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])")
_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|No|vs|etc|e\.g|i\.e)\.", re.I)


@dataclass(frozen=True)
class SentenceEvidence:
    document_id: str
    sentence_id: str
    source: str | None
    date: str | None
    headline: str | None
    text: str
    salience_score: float
    token_count: int


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    protected = _ABBREVIATION.sub(lambda match: match.group(0)[:-1] + "\ue000", cleaned)
    return [
        part.strip().replace("\ue000", ".")
        for part in _SENTENCE_BOUNDARY.split(protected) if part.strip()
    ]


def whitespace_token_count(text: str) -> int:
    return len(_TOKEN.findall(text))


class HamiltonPackingAgent:
    def __init__(self, token_budget: int = 1024, encoder: SentenceEncoder | None = None,
                 policy: PackingPolicy | None = None,
                 token_counter: Callable[[str], int] = whitespace_token_count,
                 redundancy_threshold: float = 0.92) -> None:
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        self.token_budget = token_budget
        self.encoder = encoder or HashingSentenceEncoder()
        self.policy = policy or GreedyBudgetPolicy()
        self.token_counter = token_counter
        self.redundancy_threshold = redundancy_threshold

    def pack(self, documents: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        flattened: list[dict[str, Any]] = []
        for document_index, document in enumerate(documents):
            document_id = document.get("document_id")
            text = document.get("text")
            if not isinstance(document_id, str) or not document_id:
                raise ValueError(f"document[{document_index}] requires document_id")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"document[{document_index}] requires non-empty text")
            for index, sentence in enumerate(split_sentences(text)):
                flattened.append({
                    "document_id": document_id,
                    "sentence_id": f"{document_id}:s{index:04d}",
                    "source": document.get("source"),
                    "date": document.get("date"),
                    "headline": document.get("headline"),
                    "text": sentence,
                    "token_count": self.token_counter(sentence),
                })
        candidate_token_count = sum(item["token_count"] for item in flattened)
        if not flattened:
            return {"selected_sentences": [], "token_count": 0, "token_budget": self.token_budget,
                    "coverage": 0.0, "candidate_count": 0,
                    "candidate_token_count": 0, "compression_ratio": 0.0,
                    "tokens_saved": 0}
        texts = [item["text"] for item in flattened]
        vectors = self.encoder.encode(texts)
        scores = salience_scores(texts, vectors)

        # Remove highly similar candidate duplicates before packing, keeping the
        # earlier, higher-scoring sentence and its original provenance.
        kept: list[int] = []
        redundant: set[int] = set()
        for index in sorted(range(len(texts)), key=lambda i: (-float(scores[i]), i)):
            if any(cosine_similarity(vectors[index], vectors[prior]) >= self.redundancy_threshold
                   for prior in kept):
                redundant.add(index)
                continue
            kept.append(index)
        sources = [str(flattened[i]["source"] or flattened[i]["document_id"]) for i in kept]
        costs = [flattened[i]["token_count"] for i in kept]
        decision = self.policy.select([float(scores[i]) for i in kept], costs,
                                      self.token_budget, sources)
        selected_indices = [kept[i] for i in decision.selected_indices]
        selected_indices.sort(key=lambda i: (i,))  # Keep original narrative order.
        selected_set = set(selected_indices)
        chosen = [
            SentenceEvidence(
                document_id=flattened[i]["document_id"],
                sentence_id=flattened[i]["sentence_id"],
                source=flattened[i]["source"],
                date=flattened[i]["date"],
                headline=flattened[i]["headline"],
                text=flattened[i]["text"],
                salience_score=float(scores[i]),
                token_count=flattened[i]["token_count"],
            )
            for i in selected_indices
        ]
        used_embeddings = vectors[selected_indices] if selected_indices else np.zeros((0, vectors.shape[1]))
        selected_token_count = sum(item.token_count for item in chosen)
        return {
            "selected_sentences": [asdict(item) for item in chosen],
            "token_count": selected_token_count,
            "candidate_token_count": candidate_token_count,
            "compression_ratio": (
                selected_token_count / candidate_token_count
                if candidate_token_count else 0.0
            ),
            "tokens_saved": candidate_token_count - selected_token_count,
            "token_budget": self.token_budget,
            "coverage": coverage_fraction(used_embeddings, vectors),
            "candidate_count": len(flattened),
            "selected_count": len(chosen),
            "excluded_candidates": [
                {
                    "document_id": flattened[i]["document_id"],
                    "sentence_id": flattened[i]["sentence_id"],
                    "source": flattened[i]["source"],
                    "text": flattened[i]["text"],
                    "reason": (
                        "semantic_redundancy" if i in redundant else
                        "sentence_exceeds_token_budget"
                        if flattened[i]["token_count"] > self.token_budget else
                        "not_selected_by_budget_policy"
                    ),
                }
                for i in range(len(flattened)) if i not in selected_set
            ],
            "source_count": len({item.source or item.document_id for item in chosen}),
            "policy_decision": asdict(decision),
        }
