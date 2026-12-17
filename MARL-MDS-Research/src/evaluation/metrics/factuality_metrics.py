"""Factuality evaluator registry; unavailable evaluators remain unavailable."""
from __future__ import annotations

from typing import Callable, Mapping


def factuality_status(evaluators: Mapping[str, Callable | None] | None = None
                      ) -> dict[str, object]:
    names = ("qafacteval", "alignscore", "factcc", "claim_level_precision",
             "unsupported_claim_rate", "contradiction_rate")
    return {
        name: {
            "status": "available" if evaluators and evaluators.get(name) is not None
                      else "not_available",
            "value": None,
            "limitation": "No factuality evaluator was installed or validated.",
        }
        for name in names
    }
