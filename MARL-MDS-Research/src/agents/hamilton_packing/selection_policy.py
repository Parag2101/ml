"""Actor-critic-compatible packing policy contract and deterministic baseline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class PolicyDecision:
    selected_indices: tuple[int, ...]
    log_probability: float | None = None
    value_estimate: float | None = None


class PackingPolicy(Protocol):
    def select(self, scores: Sequence[float], costs: Sequence[int], budget: int,
               source_ids: Sequence[str]) -> PolicyDecision: ...


class GreedyBudgetPolicy:
    """Non-trained baseline; policy output is suitable for later actor-critic wrapping."""

    def __init__(self, diversity_bonus: float = 0.12) -> None:
        self.diversity_bonus = diversity_bonus

    def select(self, scores: Sequence[float], costs: Sequence[int], budget: int,
               source_ids: Sequence[str]) -> PolicyDecision:
        if not (len(scores) == len(costs) == len(source_ids)):
            raise ValueError("scores, costs and source_ids must have equal lengths")
        if budget < 0:
            raise ValueError("budget cannot be negative")
        remaining = set(range(len(scores)))
        selected: list[int] = []
        used_sources: set[str] = set()
        remaining_budget = budget
        while remaining:
            candidates = [
                i for i in remaining
                if 0 < costs[i] <= remaining_budget
            ]
            if not candidates:
                break
            def utility(i: int) -> float:
                diversity = self.diversity_bonus if source_ids[i] not in used_sources else 0.0
                return (float(scores[i]) + diversity) / max(1, int(costs[i]))
            chosen = max(candidates, key=lambda i: (utility(i), -i))
            selected.append(chosen)
            remaining_budget -= int(costs[chosen])
            used_sources.add(source_ids[chosen])
            remaining.remove(chosen)
        return PolicyDecision(tuple(selected))
