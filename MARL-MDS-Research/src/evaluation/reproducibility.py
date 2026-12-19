"""Environment and experiment reproducibility manifest."""
from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

from evaluation.model_loader import runtime_diagnostics


def build_manifest(
    seed: int = 13,
    dataset_manifest_path: Path = Path("data/multinews/dataset_manifest.json"),
    test_path: Path = Path("data/multinews/test.jsonl"),
    experiment_executed: bool = False,
) -> dict[str, Any]:
    dataset = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    counts = dataset.get("counts", {})
    return {
        "status": "partial" if experiment_executed else "prepared_not_executed",
        "experiment_executed": experiment_executed,
        "seed": seed,
        "python": platform.python_version(),
        "runtime": runtime_diagnostics(),
        "dataset": {
            "source": dataset.get("source"),
            "license": dataset.get("license"),
            "manifest": str(dataset_manifest_path),
            "split_counts": {
                name: counts.get(name)
                for name in ("train", "validation", "test")
            },
            "strict_group_disjoint": dataset.get("strict_group_disjoint"),
        },
        "test_set": {
            "path": str(test_path),
            "held_out": True,
            "contamination_check_required": True,
        },
        "generation": {
            "decoding": "greedy or not applicable",
            "max_input_tokens": 1024,
            "max_output_tokens": 160,
            "batch_size": 1 if experiment_executed else "not run",
        },
        "checkpoints": "Checkpoint availability is verified separately by the evaluation run.",
        "open_problem": (
            "Training and full benchmarking are incomplete; only bounded checkpoint "
            "results are reported."
        ),
    }


def write_manifest(
    output_path: Path,
    seed: int = 13,
    dataset_manifest_path: Path = Path("data/multinews/dataset_manifest.json"),
    test_path: Path = Path("data/multinews/test.jsonl"),
    experiment_executed: bool = False,
) -> dict[str, Any]:
    manifest = build_manifest(
        seed, dataset_manifest_path, test_path, experiment_executed
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
