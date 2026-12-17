"""Explicit single-episode environments for packing, aggregation, and generation."""
from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Sequence

from .action import AggregationAction, PackingAction, validate_action
from .state import AggregationState, GenerationState, PackingState

TerminalReward = Callable[[Sequence[Mapping[str, Any]]], float]


def _finite_reward(value: float) -> float:
    reward = float(value)
    if not math.isfinite(reward):
        raise ValueError(f"Reward callbacks must return a finite value, got {reward!r}.")
    return reward


class A1PackingEnvironment:
    """Sentence-by-sentence select/reject/stop environment with hard token limits."""

    def __init__(self, example_id: str, candidates: Sequence[Mapping[str, Any]],
                 token_budget: int, terminal_reward: TerminalReward) -> None:
        if not example_id or token_budget <= 0:
            raise ValueError("example_id and a positive token_budget are required")
        if terminal_reward is None:
            raise ValueError("A measured terminal_reward callback is required; no default reward is fabricated.")
        self.example_id = example_id
        self.candidates = list(candidates)
        self.token_budget = token_budget
        self.terminal_reward = terminal_reward
        self.reset()

    def reset(self) -> PackingState:
        self.index, self.remaining = 0, self.token_budget
        self.selected: list[Mapping[str, Any]] = []
        self.done = not bool(self.candidates)
        self.stopped = False
        self.final_reward = 0.0 if self.done else None
        if self.done:
            self.final_reward = _finite_reward(self.terminal_reward(self.selected))
        return self.state()

    def state(self) -> PackingState:
        candidate = self.candidates[self.index] if not self.done and not self.stopped else None
        selectable = bool(candidate and 0 < int(candidate.get("token_count", 0)) <= self.remaining)
        return PackingState(
            example_id=self.example_id,
            candidate_index=self.index,
            candidate_count=len(self.candidates),
            remaining_budget=self.remaining,
            token_budget=self.token_budget,
            selected_sentence_ids=tuple(str(item["sentence_id"]) for item in self.selected),
            represented_document_ids=tuple(sorted({str(item["document_id"]) for item in self.selected})),
            coverage=len(self.selected) / max(len(self.candidates), 1),
            redundancy=0.0,
            candidate=candidate,
            action_mask=(selectable, not self.done and not self.stopped, not self.done and not self.stopped),
        )

    def step(self, action: int) -> tuple[PackingState, float, bool, dict[str, Any]]:
        state = self.state()
        action = validate_action(int(action), state.action_mask)
        reward = 0.0
        if action == PackingAction.SELECT:
            candidate = self.candidates[self.index]
            cost = int(candidate["token_count"])
            self.selected.append(candidate)
            self.remaining -= cost
            self.index += 1
        elif action == PackingAction.REJECT:
            self.index += 1
        else:
            self.stopped = True
        if self.index >= len(self.candidates) or self.stopped:
            self.done = True
            reward = _finite_reward(self.terminal_reward(self.selected))
            self.final_reward = reward
        return self.state(), reward, self.done, {
            "selected_sentence_ids": [str(item["sentence_id"]) for item in self.selected],
            "remaining_budget": self.remaining,
            "invalid_actions": 0,
        }


class A2AggregationEnvironment:
    """Pairwise align-or-preserve environment; never merges conflicting evidence."""

    def __init__(self, example_id: str, candidate_pairs: Sequence[Mapping[str, Any]],
                 terminal_reward: Callable[[Sequence[Mapping[str, Any]]], float]) -> None:
        if terminal_reward is None:
            raise ValueError("A measured terminal_reward callback is required.")
        self.example_id, self.pairs = example_id, list(candidate_pairs)
        self.terminal_reward = terminal_reward
        self.reset()

    def reset(self) -> AggregationState:
        self.index = 0
        self.decisions: list[dict[str, Any]] = []
        self.done = not self.pairs
        self.final_reward = _finite_reward(self.terminal_reward(self.decisions)) if self.done else None
        return self.state()

    def state(self) -> AggregationState:
        pair = self.pairs[self.index] if not self.done else {}
        return AggregationState(
            self.example_id, self.index, len(self.pairs),
            pair.get("left_sentence_id"), pair.get("right_sentence_id"),
            bool(pair.get("conflict_candidate", False)),
            (not self.done, not self.done),
        )

    def step(self, action: int) -> tuple[AggregationState, float, bool, dict[str, Any]]:
        state = self.state()
        action = validate_action(int(action), state.action_mask)
        pair = self.pairs[self.index]
        decision = {
            **pair,
            "decision": "aligned" if action == AggregationAction.ALIGN else "preserved_separately",
            "conflict_resolved": False,
        }
        self.decisions.append(decision)
        self.index += 1
        self.done = self.index >= len(self.pairs)
        reward = _finite_reward(self.terminal_reward(self.decisions)) if self.done else 0.0
        if self.done:
            self.final_reward = reward
        return self.state(), reward, self.done, {"decisions": list(self.decisions)}


class A3GenerationEnvironment:
    """Token-action episode with EOS termination; reward is supplied externally."""

    def __init__(self, example_id: str, eos_token_id: int, max_length: int,
                 terminal_reward: Callable[[Sequence[int]], float],
                 action_vocab_size: int | None = None) -> None:
        if eos_token_id < 0 or max_length <= 0:
            raise ValueError("eos_token_id and max_length must be valid.")
        vocab_size = eos_token_id + 1 if action_vocab_size is None else action_vocab_size
        if vocab_size <= eos_token_id:
            raise ValueError("action_vocab_size must include all token ids through eos_token_id.")
        if terminal_reward is None:
            raise ValueError("A measured terminal_reward callback is required.")
        self.example_id, self.eos = example_id, eos_token_id
        self.max_length, self.terminal_reward = max_length, terminal_reward
        self.action_vocab_size = vocab_size
        self.reset()

    def reset(self) -> GenerationState:
        self.tokens: list[int] = []
        self.done = False
        self.final_reward: float | None = None
        return self.state()

    def state(self) -> GenerationState:
        return GenerationState(self.example_id, tuple(self.tokens), self.max_length,
                               self.eos, self.done,
                               action_mask=(True,) * self.action_vocab_size)

    def step(self, token_id: int) -> tuple[GenerationState, float, bool, dict[str, Any]]:
        if self.done:
            raise ValueError("Cannot append a token after episode termination.")
        if token_id < 0:
            raise ValueError("token_id cannot be negative.")
        self.tokens.append(int(token_id))
        self.done = token_id == self.eos or len(self.tokens) >= self.max_length
        reward = _finite_reward(self.terminal_reward(self.tokens)) if self.done else 0.0
        if self.done:
            self.final_reward = reward
        return self.state(), reward, self.done, {"termination": "eos" if token_id == self.eos else
                                                  "max_length" if self.done else None}
