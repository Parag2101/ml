"""Discover and validate baseline/Proposed model configurations without downloads."""
from __future__ import annotations

import importlib.util
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    architecture: str
    checkpoint: str
    task_adaptation: str
    context_limit: int | None
    fine_tuning_required: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "bart": ModelSpec("BART", "Encoder-decoder", "facebook/bart-large-cnn", "Appropriate for SDS; no claimed MDS fine-tuning", 1024, True),
    "pegasus": ModelSpec("PEGASUS", "Encoder-decoder", "google/pegasus-xsum", "XSum checkpoint; NewsSumm adaptation not verified", 1024, True),
    "t5": ModelSpec("T5", "Text-to-text", "google/flan-t5-base", "Instruction checkpoint; summarization adaptation required", 512, True),
    "led": ModelSpec("LED", "Long-context encoder-decoder", "allenai/led-base-16384", "Long-context adaptation required", 16384, True),
    "primera": ModelSpec("PRIMERA", "Sparse MDS Transformer", "allenai/PRIMERA-multinews", "MDS checkpoint; verify MDS benchmark compatibility", 4096, True),
    "bigbird_pegasus": ModelSpec("BigBird-Pegasus", "Sparse encoder-decoder", "google/bigbird-pegasus-large-arxiv", "ArXiv checkpoint; domain adaptation required", 4096, True),
    "marl_mds": ModelSpec("MARL-MDS", "A1 packing + A2 aggregation + A3 generation", "No trained checkpoint", "No RL/SFT checkpoint exists", 1024, True),
}


def runtime_diagnostics() -> dict[str, Any]:
    torch_available = importlib.util.find_spec("torch") is not None
    transformers_available = importlib.util.find_spec("transformers") is not None
    return {
        "python": platform.python_version(),
        "torch_installed": torch_available,
        "transformers_installed": transformers_available,
        "nvidia_smi": shutil.which("nvidia-smi"),
        "cuda_version": None,
        "gpu_model": None,
    }


def model_configurations() -> list[dict[str, Any]]:
    return [asdict(spec) for spec in MODEL_SPECS.values()]


def validate_checkpoint(spec: ModelSpec) -> dict[str, Any]:
    torch_available = importlib.util.find_spec("torch") is not None
    transformers_available = importlib.util.find_spec("transformers") is not None
    result = {
        "model": spec.model_id,
        "checkpoint": spec.checkpoint,
        "status": "blocked",
        "loads": False,
        "parameter_count": None,
        "reason": (
            "Optional Torch/Transformers runtime is available, but no verified local "
            "checkpoint exists and this runner does not download or fabricate baseline loads."
            if torch_available and transformers_available
            else "No optional Torch/Transformers runtime or verified local checkpoint."
        ),
    }
    if spec.model_id == "MARL-MDS":
        result["reason"] = "Agent 3 completed no training and saved no model checkpoint."
    return result
