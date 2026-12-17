"""Typed discrete actions and masking utilities."""
from __future__ import annotations

from enum import IntEnum
from typing import Sequence


class PackingAction(IntEnum):
    SELECT = 0
    REJECT = 1
    STOP = 2


class AggregationAction(IntEnum):
    ALIGN = 0
    PRESERVE_SEPARATE = 1


def validate_action(action: int, mask: Sequence[bool]) -> int:
    if not isinstance(action, int) or action < 0 or action >= len(mask):
        raise ValueError(f"Action index {action!r} is outside action space.")
    if not mask[action]:
        raise ValueError(f"Action index {action} is invalid in current state.")
    return action


def mask_logits(logits, mask):
    """Return policy logits with invalid actions excluded (torch, lazy import)."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install torch to mask neural policy logits.") from exc
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    if logits.shape[-1] != mask_tensor.shape[-1]:
        raise ValueError("Action mask width must match policy action width.")
    return logits.masked_fill(~mask_tensor, torch.finfo(logits.dtype).min)
