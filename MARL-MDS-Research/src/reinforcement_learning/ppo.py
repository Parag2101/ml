"""Clipped PPO update with entropy/value terms and optional reference-policy KL."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class PPOConfig:
    clip_epsilon: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    kl_coefficient: float = 0.02
    max_gradient_norm: float = 0.5
    epochs: int = 4


def ppo_update(policy: Any, optimizer: Any, batch: Mapping[str, Any],
               config: PPOConfig = PPOConfig()) -> dict[str, float]:
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("Install torch to update PPO policies.") from exc
    required = {"observations", "actions", "old_log_probabilities", "returns", "advantages"}
    missing = required - batch.keys()
    if missing:
        raise ValueError(f"PPO batch missing fields: {sorted(missing)}")
    observations = batch["observations"]
    actions = batch["actions"].long()
    old_logp = batch["old_log_probabilities"].detach()
    returns = batch["returns"].detach()
    advantages = batch["advantages"].detach()
    masks = batch.get("action_masks")
    reference_logits = batch.get("reference_logits")
    if not (len(observations) == len(actions) == len(old_logp) == len(returns) == len(advantages)):
        raise ValueError("PPO batch tensors must have the same batch size.")
    if (config.epochs <= 0 or config.clip_epsilon <= 0 or config.max_gradient_norm <= 0
            or min(config.value_coefficient, config.entropy_coefficient,
                   config.kl_coefficient) < 0):
        raise ValueError("PPO epochs/clip/gradient norm must be positive and loss coefficients non-negative.")
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    totals: dict[str, float] = {}
    updates = 0
    for _ in range(config.epochs):
        new_logp, entropy, values, logits = policy.evaluate_actions(observations, actions, masks)
        ratio = (new_logp - old_logp).exp()
        unclipped = ratio * advantages
        clipped = ratio.clamp(1.0 - config.clip_epsilon, 1.0 + config.clip_epsilon) * advantages
        actor_loss = -torch.minimum(unclipped, clipped).mean()
        critic_loss = functional.mse_loss(values, returns)
        entropy_mean = entropy.mean()
        kl = torch.zeros((), device=logits.device)
        if reference_logits is not None and config.kl_coefficient:
            from .kl_regularization import categorical_kl
            selected_reference = reference_logits.to(logits.device)
            if masks is not None:
                selected_masks = masks.to(logits.device)
            else:
                selected_masks = None
            kl = categorical_kl(selected_reference, logits, selected_masks)
        loss = (
            actor_loss + config.value_coefficient * critic_loss
            - config.entropy_coefficient * entropy_mean
            + config.kl_coefficient * kl
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), config.max_gradient_norm)
        optimizer.step()
        approximate_kl = (old_logp - new_logp.detach()).mean()
        clip_fraction = ((ratio - 1.0).abs() > config.clip_epsilon).float().mean()
        values_now = {
            "loss": loss, "actor_loss": actor_loss, "critic_loss": critic_loss,
            "entropy": entropy_mean, "kl": kl, "approximate_kl": approximate_kl,
            "clip_fraction": clip_fraction, "gradient_norm": gradient_norm,
        }
        for key, value in values_now.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().cpu())
        updates += 1
    return {key: value / updates for key, value in totals.items()}


def sequence_ppo_loss(new_token_log_probabilities, old_token_log_probabilities,
                      advantages, token_mask, values, returns, entropy,
                      clip_epsilon: float = 0.2, value_coefficient: float = 0.5,
                      entropy_coefficient: float = 0.01,
                      reference_token_log_probabilities=None,
                      kl_coefficient: float = 0.02) -> dict[str, Any]:
    """Token-level PPO objective for a seq2seq policy's teacher-forced output.

    The caller supplies logits-derived log probabilities for sampled summary tokens.
    Padding is excluded by ``token_mask``; no PPO update is possible from generated
    text alone without these old/new policy probabilities.
    """
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("Install torch to compute sequence PPO loss.") from exc
    if not (new_token_log_probabilities.shape == old_token_log_probabilities.shape
            == token_mask.shape):
        raise ValueError("Token log probabilities and token_mask must have matching shapes.")
    if (clip_epsilon <= 0 or value_coefficient < 0 or entropy_coefficient < 0
            or kl_coefficient < 0):
        raise ValueError("PPO clip epsilon must be positive and loss coefficients non-negative.")
    if (new_token_log_probabilities.ndim != 2 or advantages.ndim != 1
            or values.ndim != 1 or returns.shape != values.shape
            or advantages.shape[0] != token_mask.shape[0]
            or values.shape[0] != token_mask.shape[0]
            or entropy.shape != token_mask.shape):
        raise ValueError("Advantages, returns and values must align by batch.")
    if (reference_token_log_probabilities is not None
            and reference_token_log_probabilities.shape != token_mask.shape):
        raise ValueError("Reference token log probabilities must match token_mask.")
    mask = token_mask.to(dtype=new_token_log_probabilities.dtype)
    denominator = mask.sum().clamp_min(1.0)
    ratio = (new_token_log_probabilities - old_token_log_probabilities.detach()).exp()
    sequence_advantages = advantages.detach().unsqueeze(-1)
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    actor_loss = -(torch.minimum(ratio * sequence_advantages,
                                 clipped_ratio * sequence_advantages) * mask).sum() / denominator
    critic_loss = functional.mse_loss(values, returns.detach())
    entropy_mean = (entropy * mask).sum() / denominator
    kl = torch.zeros((), dtype=actor_loss.dtype, device=actor_loss.device)
    if reference_token_log_probabilities is not None:
        token_kl = new_token_log_probabilities - reference_token_log_probabilities.detach()
        kl = (token_kl * mask).sum() / denominator
    loss = (
        actor_loss + value_coefficient * critic_loss
        - entropy_coefficient * entropy_mean + kl_coefficient * kl
    )
    return {
        "loss": loss,
        "actor_loss": actor_loss,
        "critic_loss": critic_loss,
        "entropy": entropy_mean,
        "kl": kl,
        "mean_ratio": (ratio * mask).sum() / denominator,
    }
