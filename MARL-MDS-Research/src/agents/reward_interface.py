"""Reward interfaces and measured components for later policy optimization."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence


class ScaleNormalizer:
    """Map a declared raw range to [0, 1]; clipping is explicit and documented."""

    def __init__(self, minimum: float, maximum: float) -> None:
        if maximum <= minimum:
            raise ValueError("maximum must exceed minimum")
        self.minimum, self.maximum = minimum, maximum

    def normalize(self, value: float) -> float:
        return max(0.0, min(1.0, (value - self.minimum) / (self.maximum - self.minimum)))


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, 1):
            current.append(previous[index - 1] + 1 if token == other else max(previous[index], current[-1]))
        previous = current
    return previous[-1]


class RougeLReward:
    """ROUGE-L F1 in [0,1]; simple token LCS baseline."""

    name = "rouge_l"
    raw_range = (0.0, 1.0)

    def compute(self, summary: str, reference: str | None,
                evidence: list[Mapping[str, Any]]) -> float | None:
        if not reference:
            return None
        candidate, target = _tokens(summary), _tokens(reference)
        if not candidate or not target:
            return 0.0
        overlap = _lcs_length(candidate, target)
        precision, recall = overlap / len(candidate), overlap / len(target)
        return 2 * precision * recall / max(precision + recall, 1e-12)


class BERTScoreReward:
    """Optional BERTScore adapter; returns None when no reference is supplied."""

    name = "bertscore_f1"
    raw_range = (0.0, 1.0)

    def __init__(self, model_type: str = "roberta-large", device: str | None = None) -> None:
        self.model_type, self.device = model_type, device

    def compute(self, summary: str, reference: str | None,
                evidence: list[Mapping[str, Any]]) -> float | None:
        if not reference:
            return None
        try:
            from bert_score import score
        except ImportError as exc:
            raise RuntimeError("Install bert-score to compute BERTScoreReward.") from exc
        _, _, f1 = score([summary], [reference], model_type=self.model_type, device=self.device)
        return float(f1[0].item())


class FactualConsistencyReward:
    """Adapter contract for a factuality evaluator; never fakes a factuality score."""

    name = "factual_consistency"
    raw_range = (0.0, 1.0)

    def __init__(self, scorer: Any | None = None) -> None:
        self.scorer = scorer

    def compute(self, summary: str, reference: str | None,
                evidence: list[Mapping[str, Any]]) -> float | None:
        if self.scorer is None:
            return None
        value = float(self.scorer(summary, evidence))
        if not 0.0 <= value <= 1.0:
            raise ValueError("Factuality scorer must return a value in [0,1].")
        return value


class InformationCoverageReward:
    """Evidence sentence lexical coverage estimate in [0,1], not semantic entailment."""

    name = "information_coverage"
    raw_range = (0.0, 1.0)

    def compute(self, summary: str, reference: str | None,
                evidence: list[Mapping[str, Any]]) -> float:
        words = set(_tokens(summary))
        if not words or not evidence:
            return 0.0
        covered = sum(bool(words & set(_tokens(str(item["text"])))) for item in evidence)
        return covered / len(evidence)


class RedundancyPenalty:
    """Repeated-token fraction in [0,1]; higher means more redundancy."""

    name = "redundancy_penalty"
    raw_range = (0.0, 1.0)

    def compute(self, summary: str, reference: str | None,
                evidence: list[Mapping[str, Any]]) -> float:
        tokens = _tokens(summary)
        return 0.0 if not tokens else 1.0 - len(set(tokens)) / len(tokens)


class SummaryLengthPenalty:
    """Normalized deviation from a configured ideal length, in [0,1]."""

    name = "summary_length_penalty"
    raw_range = (0.0, 1.0)

    def __init__(self, target_words: int = 120, tolerance: int = 80) -> None:
        if target_words <= 0 or tolerance <= 0:
            raise ValueError("target_words and tolerance must be positive")
        self.target_words, self.tolerance = target_words, tolerance

    def compute(self, summary: str, reference: str | None,
                evidence: list[Mapping[str, Any]]) -> float:
        return min(1.0, abs(len(_tokens(summary)) - self.target_words) / self.tolerance)


DEFAULT_REWARDS = (
    RougeLReward(), InformationCoverageReward(), RedundancyPenalty(), SummaryLengthPenalty(),
)
