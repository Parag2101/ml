"""Evidence-linked deterministic fallback and output claim attribution."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence


_WORD = re.compile(r"\w+", flags=re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {token.casefold() for token in _WORD.findall(text)}


def attribute_sentences(summary: str, evidence: Sequence[Mapping[str, Any]],
                        threshold: float = 0.18) -> list[dict[str, Any]]:
    citations = []
    for sentence in re.split(r"(?<=[.!?])\s+", summary.strip()):
        claim = _tokens(sentence)
        if not claim:
            continue
        supports = []
        for item in evidence:
            content = _tokens(str(item["text"]))
            similarity = len(claim & content) / max(1, len(claim | content))
            if similarity >= threshold:
                supports.append({
                    "sentence_id": item["sentence_id"],
                    "document_id": item["document_id"],
                    "source": item.get("source"),
                    "overlap_score": round(similarity, 4),
                })
        citations.append({"claim": sentence, "evidence": supports, "supported": bool(supports)})
    return citations


class EvidenceOnlyDecoder:
    """Offline extractive baseline used where a pretrained backbone is unavailable."""

    def generate(self, evidence: Sequence[Mapping[str, Any]], max_output_words: int = 120,
                 **_: Any) -> str:
        selected = []
        word_total = 0
        for item in evidence:
            sentence = str(item["text"]).strip()
            count = len(_WORD.findall(sentence))
            if not sentence or word_total + count > max_output_words:
                continue
            selected.append(sentence)
            word_total += count
        return " ".join(selected)
