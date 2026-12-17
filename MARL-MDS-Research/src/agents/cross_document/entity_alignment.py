"""Conservative surface-form and numeric/date fact extraction."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Mapping, Sequence


_ENTITY = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,})){0,3}\b")
_NUMBER = re.compile(r"(?<!\w)(?:[$€£₹]\s*)?\d[\d,.]*(?:\s?(?:%|percent|million|billion|crore|lakh))?", re.I)
_DATE = re.compile(r"\b(?:\d{1,2}\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b", re.I)
_STOP_ENTITIES = {"The", "A", "An", "He", "She", "They", "It", "This", "That", "Monday", "Tuesday"}


def extract_entities_and_facts(evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    entities: dict[str, list[dict[str, Any]]] = defaultdict(list)
    facts: list[dict[str, Any]] = []
    for item in evidence:
        text = str(item["text"])
        common = {
            "document_id": item["document_id"],
            "sentence_id": item["sentence_id"],
            "source": item.get("source"),
            "date": item.get("date"),
            "headline": item.get("headline"),
            "text": text,
        }
        seen: set[str] = set()
        for match in _ENTITY.finditer(text):
            surface = match.group(0).strip()
            normalized = surface.casefold()
            if surface in _STOP_ENTITIES or len(surface) < 3 or normalized in seen:
                continue
            seen.add(normalized)
            entities[normalized].append({**common, "surface": surface})
        for match in _NUMBER.finditer(text):
            facts.append({**common, "kind": "number", "value": match.group(0).strip()})
        for match in _DATE.finditer(text):
            facts.append({**common, "kind": "date", "value": match.group(0).strip()})
    return {
        "entities": [{"canonical_surface": mentions[0]["surface"], "normalized": key,
                      "mentions": mentions}
                     for key, mentions in sorted(entities.items())],
        "facts": facts,
    }
