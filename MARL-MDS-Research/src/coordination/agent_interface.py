"""Stable protocols for independently replaceable policies and agents."""
from __future__ import annotations

from typing import Any, Mapping, Protocol


class Agent(Protocol):
    def run(self, payload: Mapping[str, Any]) -> Mapping[str, Any]: ...


class RewardComponent(Protocol):
    name: str

    def compute(self, summary: str, reference: str | None,
                evidence: list[Mapping[str, Any]]) -> float | None: ...


class ActorCriticPolicy(Protocol):
    """Agent 3 may implement this policy API; no training is performed here."""

    def act(self, observation: Mapping[str, Any], deterministic: bool = False) -> Mapping[str, Any]: ...

    def evaluate_actions(self, observation: Mapping[str, Any],
                         actions: Mapping[str, Any]) -> Mapping[str, float]: ...
