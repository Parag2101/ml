"""BERTScore adapter that requires an installed model scorer."""
from __future__ import annotations

from typing import Any


class SemanticReward:
    name = "bertscore_f1"
    raw_range = (0.0, 1.0)

    def __init__(self, scorer: Any | None = None, model_type: str = "roberta-large",
                 device: str | None = None) -> None:
        self.scorer, self.model_type, self.device = scorer, model_type, device

    def compute(self, summary: str, reference: str | None) -> float | None:
        if not reference:
            return None
        if self.scorer is not None:
            score = float(self.scorer(summary, reference))
        else:
            try:
                from bert_score import score as bert_score
            except ImportError as exc:
                raise RuntimeError("Install bert-score to compute semantic reward.") from exc
            _, _, f1 = bert_score([summary], [reference], model_type=self.model_type, device=self.device)
            score = float(f1[0].item())
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"BERTScore F1 must be in [0,1], received {score}.")
        return score
