"""REINFORCE policy-gradient loss and rollout update helper."""
from __future__ import annotations


def reinforce_loss(log_probabilities, returns, entropy=None, entropy_weight: float = 0.0):
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install torch to optimize REINFORCE policies.") from exc
    returns = torch.as_tensor(returns, dtype=log_probabilities.dtype, device=log_probabilities.device)
    if returns.shape != log_probabilities.shape:
        raise ValueError("returns and log_probabilities must have equal shape")
    loss = -(log_probabilities * returns.detach()).mean()
    if entropy is not None:
        loss -= entropy_weight * entropy.mean()
    return loss


def reinforce_update(policy, optimizer, batch, entropy_weight: float = 0.01,
                     max_gradient_norm: float = 0.5) -> dict[str, float]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install torch to optimize REINFORCE policies.") from exc
    logp, entropy, _, _ = policy.evaluate_actions(
        batch["observations"], batch["actions"], batch.get("action_masks")
    )
    returns = batch["returns"].to(logp.device)
    loss = reinforce_loss(logp, returns, entropy, entropy_weight)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_gradient_norm)
    optimizer.step()
    return {
        "policy_loss": float(loss.detach().cpu()),
        "entropy": float(entropy.mean().detach().cpu()),
        "gradient_norm": float(norm.detach().cpu()),
    }
