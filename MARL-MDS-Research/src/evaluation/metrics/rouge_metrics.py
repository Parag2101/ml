"""ROUGE-n and ROUGE-L precision, recall and F1 over regex word tokens.

Limitation: lexical overlap does not measure factuality or semantics.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable, Sequence


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", str(text).casefold(), flags=re.UNICODE)


def _ngrams(tokens: Sequence[str], size: int) -> Counter:
    return Counter(tuple(tokens[index:index + size])
                   for index in range(max(len(tokens) - size + 1, 0)))


def _lcs(left: Sequence[str], right: Sequence[str]) -> int:
    prior = [0] * (len(right) + 1)
    for token in left:
        current = [0]
        for index, other in enumerate(right, 1):
            current.append(prior[index - 1] + 1 if token == other else
                           max(prior[index], current[-1]))
        prior = current
    return prior[-1]


def _lcs_right_indices(reference: Sequence[str], candidate: Sequence[str]) -> set[int]:
    rows, columns = len(reference), len(candidate)
    lengths = [[0] * (columns + 1) for _ in range(rows + 1)]
    for row in range(1, rows + 1):
        for column in range(1, columns + 1):
            if reference[row - 1] == candidate[column - 1]:
                lengths[row][column] = lengths[row - 1][column - 1] + 1
            else:
                lengths[row][column] = max(
                    lengths[row - 1][column], lengths[row][column - 1]
                )
    matched = set()
    row, column = rows, columns
    while row and column:
        if reference[row - 1] == candidate[column - 1]:
            matched.add(row - 1)
            row -= 1
            column -= 1
        elif lengths[row - 1][column] >= lengths[row][column - 1]:
            row -= 1
        else:
            column -= 1
    return matched


def _sentences(text: str) -> list[list[str]]:
    return [
        _tokens(sentence)
        for sentence in re.split(r"(?<=[.!?])\s+", str(text).strip())
        if sentence.strip()
    ]


def _rouge_lsum(prediction: str, reference: str) -> dict[str, float]:
    candidate_sentences = _sentences(prediction)
    reference_sentences = _sentences(reference)
    overlap = 0
    for reference_sentence in reference_sentences:
        matched_union: set[int] = set()
        for candidate_sentence in candidate_sentences:
            matched_union.update(
                _lcs_right_indices(reference_sentence, candidate_sentence)
            )
        overlap += len(matched_union)
    candidate_length = sum(map(len, candidate_sentences))
    reference_length = sum(map(len, reference_sentences))
    return _prf(overlap, candidate_length, reference_length)


def _prf(overlap: int, candidate_count: int, reference_count: int) -> dict[str, float]:
    if not candidate_count or not reference_count:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    precision = overlap / candidate_count
    recall = overlap / reference_count
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1}


def rouge_score(prediction: str, reference: str) -> dict[str, float]:
    candidate, target = _tokens(prediction), _tokens(reference)
    output: dict[str, float] = {}
    for n in (1, 2):
        candidate_ngrams, target_ngrams = _ngrams(candidate, n), _ngrams(target, n)
        overlap = sum((candidate_ngrams & target_ngrams).values())
        output[f"rouge{n}_p"] = _prf(overlap, sum(candidate_ngrams.values()), sum(target_ngrams.values()))["precision"]
        output[f"rouge{n}_r"] = _prf(overlap, sum(candidate_ngrams.values()), sum(target_ngrams.values()))["recall"]
        output[f"rouge{n}_f1"] = _prf(overlap, sum(candidate_ngrams.values()), sum(target_ngrams.values()))["f1"]
    output.update({
        "rougeL_p": _prf(_lcs(candidate, target), len(candidate), len(target))["precision"],
        "rougeL_r": _prf(_lcs(candidate, target), len(candidate), len(target))["recall"],
        "rougeL_f1": _prf(_lcs(candidate, target), len(candidate), len(target))["f1"],
    })
    lsum = _rouge_lsum(prediction, reference)
    output.update({
        "rougeLsum_p": lsum["precision"],
        "rougeLsum_r": lsum["recall"],
        "rougeLsum_f1": lsum["f1"],
    })
    return output


def rouge_rows(prediction_reference_pairs: Iterable[tuple[str, str]]) -> dict[str, float]:
    pairs = list(prediction_reference_pairs)
    if not pairs:
        raise ValueError("At least one prediction/reference pair is required.")
    keys = tuple(rouge_score(*pairs[0]))
    totals = {key: 0.0 for key in keys}
    for prediction, reference in pairs:
        for key, value in rouge_score(prediction, reference).items():
            totals[key] += value
    return {key: value / len(pairs) for key, value in totals.items()}
