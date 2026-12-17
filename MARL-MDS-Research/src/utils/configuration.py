"""Validated YAML model and per-agent configuration loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Install PyYAML to load the checked-in model configs.") from exc
    with path.open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    return value


def require_keys(value: Mapping[str, Any], keys: set[str], context: str) -> None:
    missing = keys - value.keys()
    if missing:
        raise ValueError(f"{context} missing required keys: {sorted(missing)}")
