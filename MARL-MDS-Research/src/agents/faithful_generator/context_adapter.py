"""Convert the A2 structured representation into a bounded evidence prompt."""
from __future__ import annotations

from typing import Any, Mapping


def build_evidence_context(aggregated: Mapping[str, Any]) -> str:
    fused = aggregated.get("fused_evidence", {})
    items = fused.get("items", [])
    if not items:
        return ""
    lines = ["Summarize only the evidence below. Preserve disagreements; do not infer missing facts."]
    entities = aggregated.get("entities", [])
    if entities:
        names = sorted({str(entity["canonical_surface"]) for entity in entities})
        lines.append("Observed entity spellings: " + "; ".join(names))
    facts = aggregated.get("entity_facts", [])
    if facts:
        lines.append("Observed numerical/date facts (retain their evidence context):")
        for fact in facts:
            lines.append(
                f"[{fact['sentence_id']} | {fact['kind']}={fact['value']}] {fact['text']}"
            )
    for item in items:
        source = item.get("source") or "unknown source"
        date = item.get("date") or "unknown date"
        lines.append(f"[{item['sentence_id']} | source={source} | date={date}] {item['text']}")
    conflicts = aggregated.get("contradiction_candidates", [])
    if conflicts:
        lines.append("Unresolved evidence differences (do not merge as settled facts):")
        for conflict in conflicts:
            lines.append(
                f"[{conflict['classification']}] {conflict['left']['text']} "
                f"VERSUS {conflict['right']['text']}"
            )
    return "\n".join(lines)
