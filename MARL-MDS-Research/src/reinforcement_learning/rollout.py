"""Collect one discrete-agent episode and preserve old-policy statistics."""
from __future__ import annotations

from typing import Any, Callable


def collect_episode(environment: Any, policy: Any,
                    observation_encoder: Callable[[Any], Any],
                    reference_policy: Any | None = None,
                    device: str = "cpu") -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install torch to collect neural policy rollouts.") from exc
    state = environment.reset()
    observations, masks, actions = [], [], []
    old_logps, values, rewards, dones, reference_logits = [], [], [], [], []
    while not environment.done:
        observation = torch.as_tensor(observation_encoder(state), dtype=torch.float32, device=device)
        mask = torch.as_tensor(state.action_mask, dtype=torch.bool, device=device)
        with torch.no_grad():
            decision = policy.act(observation, action_mask=mask)
        action = int(decision["actions"].item())
        observations.append(observation.detach())
        masks.append(mask.detach())
        actions.append(action)
        old_logps.append(decision["log_probabilities"].detach())
        values.append(decision["values"].detach())
        if reference_policy is not None:
            with torch.no_grad():
                _, _, _, reference_logits_row = reference_policy.evaluate_actions(
                    observation, torch.as_tensor(action, device=device), mask
                )
            reference_logits.append(reference_logits_row.detach())
        state, reward, done, _ = environment.step(action)
        rewards.append(float(reward))
        dones.append(bool(done))
    if not actions:
        return {
            "observations": torch.zeros((0, 0), device=device),
            "actions": torch.zeros((0,), dtype=torch.long, device=device),
            "rewards": torch.zeros((0,), dtype=torch.float32, device=device),
            "values": torch.zeros((0,), dtype=torch.float32, device=device),
            "old_log_probabilities": torch.zeros((0,), dtype=torch.float32, device=device),
            "dones": torch.zeros((0,), dtype=torch.bool, device=device),
        }
    batch = {
        "observations": torch.stack(observations),
        "action_masks": torch.stack(masks),
        "actions": torch.tensor(actions, dtype=torch.long, device=device),
        "old_log_probabilities": torch.stack(old_logps),
        "values": torch.stack(values),
        "rewards": torch.tensor(rewards, dtype=torch.float32, device=device),
        "dones": torch.tensor(dones, dtype=torch.bool, device=device),
    }
    if reference_logits:
        batch["reference_logits"] = torch.stack(reference_logits)
    return batch
