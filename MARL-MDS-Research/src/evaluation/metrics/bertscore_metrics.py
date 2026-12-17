"""BERTScore adapter with explicit unavailable-state behavior."""
from __future__ import annotations

import importlib.util


def bertscore(predictions: list[str], references: list[str],
              model_type: str = "microsoft/deberta-xlarge-mnli") -> dict[str, object] | None:
    if not predictions or len(predictions) != len(references):
        raise ValueError("Predictions and references must be non-empty and aligned.")
    if importlib.util.find_spec("bert_score") is None:
        return None
    from bert_score import score
    precision, recall, f1 = score(predictions, references, model_type=model_type, lang="en")
    return {
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
        "model_type": model_type,
        "status": "measured",
    }
