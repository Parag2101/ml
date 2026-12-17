"""Explicit configuration/checkpoint persistence helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def save_run_manifest(path: Path, configuration: Mapping[str, Any],
                      diagnostics: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "configuration": configuration,
        "diagnostics": diagnostics,
        "rl_trained": False,
    }, indent=2, ensure_ascii=False), encoding="utf-8")


def save_torch_checkpoint(path: Path, model: Any, optimizer: Any | None = None,
                          metadata: Mapping[str, Any] | None = None) -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("Install torch before saving a model checkpoint.") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {"model_state_dict": model.state_dict(), "metadata": dict(metadata or {})}
    if optimizer is not None:
        value["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(value, path)
