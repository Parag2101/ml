"""Resume-safe checkpointing for policies, optimizers, and RNG state."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _rng_state() -> dict[str, Any]:
    import torch

    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gaussian": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def save_checkpoint(path: Path, policies: Mapping[str, Any],
                    optimizers: Mapping[str, Any], global_step: int,
                    metadata: Mapping[str, Any] | None = None) -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install torch to save a training checkpoint.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "policies": {key: value.state_dict() for key, value in policies.items()},
        "optimizers": {key: value.state_dict() for key, value in optimizers.items()},
        "global_step": int(global_step),
        "metadata": dict(metadata or {}),
        "rng": _rng_state(),
    }, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(path: Path, policies: Mapping[str, Any],
                    optimizers: Mapping[str, Any], map_location: str = "cpu") -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install torch to resume a training checkpoint.") from exc
    if not path.is_file():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    if set(checkpoint["policies"]) != set(policies):
        raise ValueError("Checkpoint policy names do not match configured agents.")
    if set(checkpoint["optimizers"]) != set(optimizers):
        raise ValueError("Checkpoint optimizer names do not match configured agents.")
    for key, policy in policies.items():
        policy.load_state_dict(checkpoint["policies"][key])
    for key, optimizer in optimizers.items():
        optimizer.load_state_dict(checkpoint["optimizers"][key])
    rng = checkpoint["rng"]
    random.setstate(rng["python"])
    numpy_state = rng["numpy"]
    np.random.set_state((
        numpy_state["algorithm"],
        np.asarray(numpy_state["keys"], dtype=np.uint32),
        numpy_state["position"],
        numpy_state["has_gaussian"],
        numpy_state["cached_gaussian"],
    ))
    torch.set_rng_state(rng["torch"].cpu())
    if torch.cuda.is_available() and rng["cuda"]:
        torch.cuda.set_rng_state_all(rng["cuda"])
    return {
        "global_step": int(checkpoint["global_step"]),
        "metadata": checkpoint["metadata"],
    }
