"""Candidate contradiction flags; never resolve or merge conflicting claims."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

from .document_encoder import parse_date

_NUMBER = re.compile(r"(?<!\w)(?:[$€£₹]\s*)?\d[\d,.]*(?:\s?(?:%|percent|million|billion|crore|lakh))?", re.I)
_WORD = re.compile(r"\w+", re.UNICODE)
_RELATION_STOP = {
    "a", "an", "the", "is", "was", "were", "are", "be", "been", "being",
    "and", "or", "but", "of", "to", "in", "on", "at", "by", "for", "from",
    "with", "as", "after", "before", "that", "this", "it", "he", "she", "they",
    "said", "says", "according", "reported",
}


def _relation_words(text: str, entity: str) -> set[str]:
    entity_words = set(_WORD.findall(entity.casefold()))
    without_entity = re.sub(re.escape(entity), " ", text, flags=re.I)
    without_numbers = _NUMBER.sub(" ", without_entity)
    return {
        token.casefold() for token in _WORD.findall(without_numbers)
        if token.casefold() not in entity_words
        and token.casefold() not in _RELATION_STOP
        and len(token) > 2
    }


def contradiction_candidates(evidence: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Flag same-entity, overlapping-context numeric disagreement conservatively.

    Different publication dates are labelled temporal-change candidates, not
    contradictions. This heuristic does not entail claim-level NLI.
    """
    mentions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in evidence:
        text = str(item["text"])
        entities = {e.casefold() for e in re.findall(
            r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-z]+|[A-Z]{2,})){0,2}\b", text)
                    if e not in {"The", "A", "An", "This", "That"}}
        numbers = [match.group(0).strip() for match in _NUMBER.finditer(text)]
        if not numbers:
            continue
        for entity in entities:
            mentions[entity].append({
                "document_id": item["document_id"], "sentence_id": item["sentence_id"],
                "source": item.get("source"), "date": item.get("date"),
                "headline": item.get("headline"), "text": text, "numbers": numbers,
                "relation_words": _relation_words(text, entity),
            })
    found = []
    seen = set()
    for entity, rows in mentions.items():
        for left_index, left in enumerate(rows):
            for right in rows[left_index + 1:]:
                if left["document_id"] == right["document_id"]:
                    continue
                if set(left["numbers"]) == set(right["numbers"]):
                    continue
                relation_overlap = left["relation_words"] & right["relation_words"]
                if not relation_overlap:
                    continue
                key = tuple(sorted((left["sentence_id"], right["sentence_id"]))) + (entity,)
                if key in seen:
                    continue
                seen.add(key)
                ldate, rdate = parse_date(left["date"]), parse_date(right["date"])
                temporal = bool(ldate and rdate and ldate.date() != rdate.date())
                found.append({
                    "entity": entity,
                    "relation_overlap": sorted(relation_overlap),
                    "left": left,
                    "right": right,
                    "classification": "temporal_change_candidate" if temporal else "possible_conflict",
                    "confidence": "low",
                    "resolved": False,
                    "warning": "Heuristic numeric disagreement; verify claim relation and source context.",
                })
    return found
