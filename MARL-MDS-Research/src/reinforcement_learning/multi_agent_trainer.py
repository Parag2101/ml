"""Independent on-policy updates for configured discrete-agent adapters."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from .actor_critic import actor_critic_update
from .advantage import discounted_returns, generalized_advantage_estimate
from .checkpoint_manager import load_checkpoint, save_checkpoint
from .credit_assignment import assign_episode_team_reward
from .ppo import PPOConfig, ppo_update
from .reinforce import reinforce_update
from .rollout import collect_episode


@dataclass
class AgentTrainingSpec:
    policy: Any
    optimizer: Any
    environment_factory: Callable[[], Any]
    observation_encoder: Callable[[Any], Any]
    reference_policy: Any | None = None


class MultiAgentTrainer:
    """Train distinct policies; the caller owns data eligibility and reward validity."""

    def __init__(self, agents: Mapping[str, AgentTrainingSpec], algorithm: str = "ppo",
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 ppo_config: PPOConfig = PPOConfig(), checkpoint_path: Path | None = None,
                 checkpoint_every_episodes: int = 0,
                 shared_reward: Callable[[Mapping[str, Any]], float] | None = None,
                 local_reward_weight: float = 0.5) -> None:
        if not agents:
            raise ValueError("At least one configured agent is required.")
        if algorithm not in {"ppo", "reinforce", "actor_critic"}:
            raise ValueError("algorithm must be ppo, reinforce, or actor_critic.")
        if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be in [0,1].")
        if checkpoint_every_episodes < 0:
            raise ValueError("checkpoint_every_episodes cannot be negative.")
        if not 0.0 <= local_reward_weight <= 1.0:
            raise ValueError("local_reward_weight must be between 0 and 1.")
        self.agents = dict(agents)
        self.algorithm, self.gamma, self.gae_lambda = algorithm, gamma, gae_lambda
        self.ppo_config = ppo_config
        self.checkpoint_path = checkpoint_path
        self.checkpoint_every_episodes = checkpoint_every_episodes
        self.shared_reward = shared_reward
        self.local_reward_weight = local_reward_weight
        self.global_step = 0

    def train(self, episodes: int, device: str = "cpu",
              resume: bool = False) -> list[dict[str, Any]]:
        if episodes <= 0:
            raise ValueError("episodes must be positive.")
        completed_episodes = 0
        if resume:
            if self.checkpoint_path is None:
                raise ValueError("resume requires checkpoint_path.")
            state = load_checkpoint(
                self.checkpoint_path,
                {key: spec.policy for key, spec in self.agents.items()},
                {key: spec.optimizer for key, spec in self.agents.items()},
                map_location=device,
            )
            self.global_step = state["global_step"]
            completed_episodes = int(state["metadata"].get("episode", 0))
        history = []
        for episode in range(episodes):
            current_episode = completed_episodes + episode + 1
            episode_metrics: dict[str, Any] = {"episode": current_episode}
            rollouts = {
                agent_id: collect_episode(
                    spec.environment_factory(), spec.policy, spec.observation_encoder,
                    spec.reference_policy, device,
                )
                for agent_id, spec in self.agents.items()
            }
            if self.shared_reward is not None:
                shared_value = float(self.shared_reward(rollouts))
                local_rewards = {
                    agent_id: rollout["rewards"].detach().cpu().tolist()
                    for agent_id, rollout in rollouts.items()
                }
                assigned = assign_episode_team_reward(
                    shared_value, local_rewards, self.local_reward_weight
                )
                for agent_id, values in assigned.items():
                    rollouts[agent_id]["rewards"] = self._tensor(values, device)
                episode_metrics["shared_reward"] = shared_value
            for agent_id, spec in self.agents.items():
                rollout = rollouts[agent_id]
                if not len(rollout["actions"]):
                    raise ValueError(f"Agent {agent_id!r} produced an empty trajectory.")
                rewards = rollout["rewards"].detach().cpu().numpy()
                if not np.isfinite(rewards).all():
                    raise ValueError(f"Agent {agent_id!r} produced a non-finite reward.")
                if self.algorithm == "ppo":
                    values = rollout["values"].detach().cpu().numpy()
                    advantages, returns = generalized_advantage_estimate(
                        rewards, values, rollout["dones"].detach().cpu().numpy(),
                        self.gamma, self.gae_lambda,
                    )
                    rollout["advantages"] = self._tensor(advantages, device)
                    rollout["returns"] = self._tensor(returns, device)
                    rollout["old_log_probabilities"] = rollout.pop("old_log_probabilities")
                    metrics = ppo_update(
                        spec.policy, spec.optimizer, rollout, self.ppo_config
                    )
                else:
                    returns = discounted_returns(rewards, self.gamma)
                    rollout["returns"] = self._tensor(returns, device)
                    if self.algorithm == "reinforce":
                        metrics = reinforce_update(spec.policy, spec.optimizer, rollout)
                    else:
                        metrics = actor_critic_update(spec.policy, spec.optimizer, rollout)
                episode_metrics[agent_id] = {
                    **metrics,
                    "episode_reward": float(rewards.sum()),
                    "episode_steps": int(len(rewards)),
                }
                self.global_step += len(rewards)
            history.append(episode_metrics)
            if (self.checkpoint_path and self.checkpoint_every_episodes
                    and current_episode % self.checkpoint_every_episodes == 0):
                save_checkpoint(
                    self.checkpoint_path,
                    {key: spec.policy for key, spec in self.agents.items()},
                    {key: spec.optimizer for key, spec in self.agents.items()},
                    self.global_step,
                    {"episode": current_episode, "algorithm": self.algorithm},
                )
        if self.checkpoint_path:
            save_checkpoint(
                self.checkpoint_path,
                {key: spec.policy for key, spec in self.agents.items()},
                {key: spec.optimizer for key, spec in self.agents.items()},
                self.global_step,
                {
                    "episode": completed_episodes + episodes,
                    "algorithm": self.algorithm,
                },
            )
        return history

    @staticmethod
    def _tensor(values, device):
        import torch
        return torch.as_tensor(values, dtype=torch.float32, device=device)
