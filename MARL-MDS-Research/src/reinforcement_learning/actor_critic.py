"""Actor-critic policy facade and observation encoding helpers."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any, Mapping, Sequence


def packer_observation(state: Mapping[str, Any], candidate_features: Sequence[float]):
    """Concatenate salience, normalized token cost, budget, coverage, redundancy.

    Document/sentence IDs remain side-channel metadata and are never hashed into
    learned state features.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install numpy to encode actor-critic observations.") from exc
    if is_dataclass(state):
        state = asdict(state)
    budget = max(int(state["token_budget"]), 1)
    remaining = max(int(state["remaining_budget"]), 0)
    base = [
        float(state.get("coverage", 0.0)),
        remaining / budget,
        float(state.get("candidate_index", 0)) / max(int(state.get("candidate_count", 1)), 1),
        float(state.get("redundancy", 0.0)),
    ]
    return np.asarray([*candidate_features, *base], dtype=np.float32)


def packing_state_observation(state: Any):
    candidate = state.candidate or {}
    return packer_observation(state, candidate.get("features", ()))


def aggregation_observation(state: Any):
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Install numpy to encode actor-critic observations.") from exc
    return np.asarray([
        float(state.pair_index) / max(int(state.pair_count), 1),
        float(state.pair_count),
        float(state.conflict_candidate),
    ], dtype=np.float32)


class ActorCriticAgent:
    def __init__(self, policy: Any) -> None:
        self.policy = policy

    def act(self, observation, action_mask=None, deterministic: bool = False):
        return self.policy.act(observation, action_mask=action_mask, deterministic=deterministic)

    def evaluate_actions(self, observation, actions, action_mask=None):
        return self.policy.evaluate_actions(observation, actions, action_mask=action_mask)


def actor_critic_update(policy, optimizer, batch, entropy_coefficient: float = 0.01,
                        value_coefficient: float = 0.5,
                        max_gradient_norm: float = 0.5):
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("Install torch to update actor-critic policies.") from exc
    logp, entropy, values, _ = policy.evaluate_actions(
        batch["observations"], batch["actions"], batch.get("action_masks")
    )
    returns = batch["returns"].to(values.device)
    advantages = returns - values.detach()
    actor_loss = -(logp * advantages).mean()
    critic_loss = functional.mse_loss(values, returns)
    entropy_value = entropy.mean()
    loss = actor_loss + value_coefficient * critic_loss - entropy_coefficient * entropy_value
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_gradient_norm)
    optimizer.step()
    return {
        "loss": float(loss.detach().cpu()),
        "actor_loss": float(actor_loss.detach().cpu()),
        "critic_loss": float(critic_loss.detach().cpu()),
        "entropy": float(entropy_value.detach().cpu()),
        "gradient_norm": float(gradient_norm.detach().cpu()),
    }
