"""ROUGE-1/2/L F1 with no external model dependency."""
from __future__ import annotations

from collections import Counter
from typing import Sequence


def _tokens(text: str) -> list[str]:
    import re
    return re.findall(r"\w+", text.casefold(), flags=re.UNICODE)


def _f1(overlap: int, candidate_count: int, reference_count: int) -> float:
    if not candidate_count or not reference_count:
        return 0.0
    precision, recall = overlap / candidate_count, overlap / reference_count
    return 2 * precision * recall / max(precision + recall, 1e-12)


def _ngrams(tokens: Sequence[str], size: int) -> Counter:
    return Counter(tuple(tokens[i:i + size]) for i in range(max(len(tokens) - size + 1, 0)))


def _lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    previous = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, 1):
            current.append(previous[index - 1] + 1 if token == other else max(previous[index], current[-1]))
        previous = current
    return previous[-1]


class RougeReward:
    name = "rouge"
    raw_range = (0.0, 1.0)

    def compute(self, summary: str, reference: str | None) -> dict[str, float] | None:
        if not reference:
            return None
        candidate, target = _tokens(summary), _tokens(reference)
        scores = {}
        for n in (1, 2):
            c, r = _ngrams(candidate, n), _ngrams(target, n)
            overlap = sum((c & r).values())
            scores[f"rouge{n}"] = _f1(overlap, sum(c.values()), sum(r.values()))
        scores["rougeL"] = _f1(_lcs_length(candidate, target), len(candidate), len(target))
        return scores
