"""Explicit team/local reward mixing for cooperative agent rollouts."""
from __future__ import annotations

import math
from typing import Mapping, Sequence


def assign_team_and_local_rewards(
    team_rewards: Sequence[float],
    local_rewards: Mapping[str, Sequence[float]],
    local_weight: float = 0.5,
) -> dict[str, list[float]]:
    if not 0.0 <= local_weight <= 1.0:
        raise ValueError("local_weight must be between 0 and 1.")
    if not local_rewards:
        raise ValueError("At least one agent's measured local rewards is required.")
    team = [float(reward) for reward in team_rewards]
    if any(not math.isfinite(reward) for reward in team):
        raise ValueError("Team rewards must be finite.")
    assigned: dict[str, list[float]] = {}
    for agent_id, rewards in local_rewards.items():
        local = [float(reward) for reward in rewards]
        if any(not math.isfinite(reward) for reward in local):
            raise ValueError(f"Local rewards for {agent_id!r} must be finite.")
        if len(local) != len(team):
            raise ValueError(
                f"Agent {agent_id!r} has {len(local)} local rewards for "
                f"{len(team)} team rewards."
            )
        assigned[agent_id] = [
            local_weight * local_reward + (1.0 - local_weight) * team_reward
            for local_reward, team_reward in zip(local, team)
        ]
    return assigned


def assign_episode_team_reward(
    team_reward: float,
    local_rewards: Mapping[str, Sequence[float]],
    local_weight: float = 0.5,
) -> dict[str, list[float]]:
    if not math.isfinite(float(team_reward)):
        raise ValueError("Team reward must be finite.")
    if not 0.0 <= local_weight <= 1.0:
        raise ValueError("local_weight must be between 0 and 1.")
    if not local_rewards:
        raise ValueError("At least one agent's measured local rewards is required.")
    assigned: dict[str, list[float]] = {}
    for agent_id, rewards in local_rewards.items():
        local = [float(reward) for reward in rewards]
        if any(not math.isfinite(reward) for reward in local):
            raise ValueError(f"Local rewards for {agent_id!r} must be finite.")
        assigned[agent_id] = [
            local_weight * float(reward) + (1.0 - local_weight) * float(team_reward)
            for reward in local
        ]
    return assigned
