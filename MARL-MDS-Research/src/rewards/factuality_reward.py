"""External factuality-scoring interface with explicit unsupported/contradiction outputs."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


class FactualityReward:
    name = "factuality"
    raw_range = (0.0, 1.0)

    def __init__(self, evaluator: Any | None = None) -> None:
        self.evaluator = evaluator

    def compute(self, summary: str, evidence: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if self.evaluator is None:
            return {
                "score": None, "unsupported_claims": None, "contradictions": None,
                "status": "scorer_unavailable",
            }
        result = self.evaluator(summary, evidence)
        if not isinstance(result, Mapping) or "score" not in result:
            raise ValueError("Factuality evaluator must return a mapping with a score.")
        score = float(result["score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError("Factuality score must be in [0,1].")
        return {
            "score": score,
            "unsupported_claims": list(result.get("unsupported_claims", [])),
            "contradictions": list(result.get("contradictions", [])),
            "status": "scored",
        }
