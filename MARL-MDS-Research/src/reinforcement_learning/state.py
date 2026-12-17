"""Agent observation structures that keep IDs and provenance outside neural tensors."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class PackingState:
    example_id: str
    candidate_index: int
    candidate_count: int
    remaining_budget: int
    token_budget: int
    selected_sentence_ids: tuple[str, ...]
    represented_document_ids: tuple[str, ...]
    coverage: float
    redundancy: float
    candidate: Mapping[str, Any] | None
    action_mask: tuple[bool, bool, bool]


@dataclass(frozen=True)
class AggregationState:
    example_id: str
    pair_index: int
    pair_count: int
    left_sentence_id: str | None
    right_sentence_id: str | None
    conflict_candidate: bool
    action_mask: tuple[bool, bool]


@dataclass(frozen=True)
class GenerationState:
    example_id: str
    generated_token_ids: tuple[int, ...]
    max_length: int
    eos_token_id: int
    done: bool
    action_mask: tuple[bool, ...] = ()
