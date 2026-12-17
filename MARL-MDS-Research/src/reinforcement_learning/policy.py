"""Optional neural policies shared by discrete A1 and A2 action spaces."""
from __future__ import annotations

from typing import Any


def build_actor_critic(input_dim: int, action_dim: int, hidden_dim: int = 256,
                       device: str = "auto") -> Any:
    if input_dim <= 0 or action_dim <= 1 or hidden_dim <= 0:
        raise ValueError("input_dim, action_dim and hidden_dim must be positive.")
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("Install torch to build trainable RL policies.") from exc

    class ActorCritic(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            )
            self.actor = nn.Linear(hidden_dim, action_dim)
            self.critic = nn.Linear(hidden_dim, 1)

        def forward(self, observations):
            latent = self.encoder(observations)
            return self.actor(latent), self.critic(latent).squeeze(-1)

        def act(self, observations, action_mask=None, deterministic: bool = False):
            from torch.distributions import Categorical
            from .action import mask_logits
            logits, values = self(observations)
            if action_mask is not None:
                logits = mask_logits(logits, action_mask)
            distribution = Categorical(logits=logits)
            actions = logits.argmax(dim=-1) if deterministic else distribution.sample()
            return {
                "actions": actions,
                "log_probabilities": distribution.log_prob(actions),
                "values": values,
                "entropy": distribution.entropy(),
                "logits": logits,
            }

        def evaluate_actions(self, observations, actions, action_mask=None):
            from torch.distributions import Categorical
            from .action import mask_logits
            logits, values = self(observations)
            if action_mask is not None:
                logits = mask_logits(logits, action_mask)
            distribution = Categorical(logits=logits)
            return distribution.log_prob(actions), distribution.entropy(), values, logits

    model = ActorCritic()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device)
