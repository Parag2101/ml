"""Configurable normalized objective; missing reward channels block training."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class RewardWeights:
    rouge: float = 0.30
    semantic: float = 0.20
    factuality: float = 0.25
    coverage: float = 0.15
    redundancy: float = 0.05
    length: float = 0.05

    def validate(self) -> None:
        values = (self.rouge, self.semantic, self.factuality, self.coverage,
                  self.redundancy, self.length)
        if any(value < 0 for value in values) or sum(values) <= 0:
            raise ValueError("Reward weights must be non-negative with positive total.")


class MissingRewardComponent(RuntimeError):
    pass


class CombinedReward:
    """Reward score in [-1,1] with component logs; requires real inputs for all channels."""

    def __init__(self, weights: RewardWeights = RewardWeights()) -> None:
        weights.validate()
        self.weights = weights

    def compute(self, components: Mapping[str, float | None]) -> dict[str, object]:
        required = ("rouge", "semantic", "factuality", "coverage", "redundancy", "length")
        missing = [key for key in required if components.get(key) is None]
        if missing:
            raise MissingRewardComponent(
                f"Cannot construct shared reward; components unavailable: {missing}"
            )
        weights = self.weights
        positive = (
            weights.rouge * float(components["rouge"])
            + weights.semantic * float(components["semantic"])
            + weights.factuality * float(components["factuality"])
            + weights.coverage * float(components["coverage"])
        )
        penalties = (
            weights.redundancy * float(components["redundancy"])
            + weights.length * float(components["length"])
        )
        normalization = sum((weights.rouge, weights.semantic, weights.factuality,
                             weights.coverage, weights.redundancy, weights.length))
        raw_score = (positive - penalties) / normalization
        if any(not 0.0 <= float(components[key]) <= 1.0 for key in required):
            raise ValueError("Each normalized reward component must be in [0,1].")
        return {
            "score": raw_score,
            "components": dict(components),
            "weights": weights.__dict__,
            "range": [-1.0, 1.0],
        }
