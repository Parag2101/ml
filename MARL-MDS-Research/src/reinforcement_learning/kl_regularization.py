"""KL constraints against a frozen supervised reference policy."""
from __future__ import annotations


def categorical_kl(reference_logits, policy_logits, action_mask=None):
    try:
        import torch
        import torch.nn.functional as functional
    except ImportError as exc:
        raise RuntimeError("Install torch to compute policy KL divergence.") from exc
    if reference_logits.shape != policy_logits.shape:
        raise ValueError("reference and policy logits must have identical shapes")
    if action_mask is not None:
        from .action import mask_logits
        reference_logits = mask_logits(reference_logits, action_mask)
        policy_logits = mask_logits(policy_logits, action_mask)
    reference_log_probs = functional.log_softmax(reference_logits, dim=-1)
    policy_log_probs = functional.log_softmax(policy_logits, dim=-1)
    reference_probs = reference_log_probs.exp()
    return (reference_probs * (reference_log_probs - policy_log_probs)).sum(dim=-1).mean()


def kl_penalty(kl_value, coefficient: float):
    if coefficient < 0:
        raise ValueError("KL coefficient cannot be negative")
    return coefficient * kl_value
