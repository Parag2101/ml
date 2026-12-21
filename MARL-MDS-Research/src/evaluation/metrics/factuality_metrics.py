"""Factuality evaluator registry; unavailable evaluators remain unavailable."""
from __future__ import annotations

from typing import Callable, Mapping


def factuality_status(evaluators: Mapping[str, Callable | None] | None = None
                      ) -> dict[str, object]:
    names = ("qafacteval", "alignscore", "factcc", "claim_level_precision",
             "unsupported_claim_rate", "contradiction_rate")
    return {
        name: {
            "status": "Not Run" if evaluators and evaluators.get(name) is not None
                      else "N/A",
            "available": bool(evaluators and evaluators.get(name) is not None),
            "value": None,
            "limitation": (
                "Evaluator is registered but has not been run."
                if evaluators and evaluators.get(name) is not None
                else "No factuality evaluator was installed or validated."
            ),
        }
        for name in names
    }
