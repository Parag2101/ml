"""Environment and experiment reproducibility manifest."""
from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

from evaluation.model_loader import runtime_diagnostics


def build_manifest(seed: int = 13) -> dict[str, Any]:
    return {
        "status": "blocked",
        "experiment_executed": False,
        "seed": seed,
        "python": platform.python_version(),
        "runtime": runtime_diagnostics(),
        "dataset": {
            "source": "Zenodo 17670865",
            "version": "1.0.0",
            "license": "CC BY 4.0",
            "sha256": "372F934101BD2DCB27AF2918709404D47817BFCC97EC07EF4A300F37430F47BA",
        },
        "test_set": {
            "path": "data/splits/test.jsonl",
            "held_out": True,
            "contamination_check_required": True,
        },
        "generation": {
            "decoding": "greedy or not applicable",
            "max_input_tokens": 1024,
            "max_output_tokens": 160,
            "batch_size": "not run",
        },
        "checkpoints": "No verified local or loadable training/evaluation checkpoints.",
        "open_problem": (
            "No verified local/loadable checkpoints; GPU unavailable; external datasets "
            "and factuality evaluators are unavailable."
        ),
    }


def write_manifest(output_path: Path, seed: int = 13) -> dict[str, Any]:
    manifest = build_manifest(seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
