"""Entity, number/date anchor, and source-sentence coverage components."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence


_ENTITY = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,})){0,3}\b")
_ANCHOR = re.compile(r"(?<!\w)(?:[$€£₹]\s*)?\d[\d,.]*(?:\s?(?:%|percent|million|billion|crore|lakh))?|\b\d{4}-\d{2}-\d{2}\b", re.I)
_STOP = {"The", "A", "An", "It", "He", "She", "They", "This", "That", "Monday"}


class CoverageReward:
    name = "information_coverage"
    raw_range = (0.0, 1.0)

    def compute(self, summary: str, evidence: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        source_text = " ".join(str(item.get("text", "")) for item in evidence)
        expected_entities = {item.casefold() for item in _ENTITY.findall(source_text) if item not in _STOP}
        summary_entities = {item.casefold() for item in _ENTITY.findall(summary) if item not in _STOP}
        expected_anchors = {item.group(0).casefold().strip() for item in _ANCHOR.finditer(source_text)}
        summary_anchors = {item.group(0).casefold().strip() for item in _ANCHOR.finditer(summary)}
        expected_sentences = [str(item.get("text", "")) for item in evidence]
        summary_tokens = set(re.findall(r"\w+", summary.casefold(), flags=re.UNICODE))
        covered_sentences = sum(
            bool(summary_tokens & set(re.findall(r"\w+", text.casefold(), flags=re.UNICODE)))
            for text in expected_sentences
        )
        return {
            "entity_coverage": len(expected_entities & summary_entities) / max(len(expected_entities), 1),
            "numeric_date_coverage": len(expected_anchors & summary_anchors) / max(len(expected_anchors), 1),
            "evidence_sentence_coverage": covered_sentences / max(len(expected_sentences), 1),
        }
