"""Discover and validate baseline/Proposed model configurations without downloads."""
from __future__ import annotations

import gc
import importlib.util
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    architecture: str
    checkpoint: str
    hub_revision: str | None
    task_adaptation: str
    context_limit: int | None
    fine_tuning_required: bool


MODEL_SPECS: dict[str, ModelSpec] = {
    "bart": ModelSpec("BART", "Encoder-decoder", "facebook/bart-large-cnn", "37f520fa929c961707657b28798b30c003dd100b", "CNN/DailyMail checkpoint; Multi-News adaptation not verified", 1024, True),
    "pegasus": ModelSpec("PEGASUS", "Encoder-decoder", "google/pegasus-xsum", "8d8ffc158a3bee9fbb03afacdfc347c823c5ec8b", "XSum checkpoint; Multi-News adaptation not verified", 1024, True),
    "t5": ModelSpec("T5", "Text-to-text", "google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2", "Instruction checkpoint; summarization adaptation required", 512, True),
    "led": ModelSpec("LED", "Long-context encoder-decoder", "allenai/led-base-16384", "38335783885b338d93791936c54bb4be46bebed9", "Long-context checkpoint; Multi-News adaptation not verified", 16384, True),
    "primera": ModelSpec("PRIMERA", "Sparse MDS Transformer", "allenai/PRIMERA-multinews", "1b507148874734de104f3a5e98a69f384db616fe", "Multi-News MDS checkpoint; benchmark compatibility still requires verification", 4096, True),
    "bigbird_pegasus": ModelSpec("BigBird-Pegasus", "Sparse encoder-decoder", "google/bigbird-pegasus-large-arxiv", "c5ae494f3d319933617d513f8491c5be87f5d35b", "ArXiv checkpoint; domain adaptation required", 4096, True),
    "marl_mds": ModelSpec("MARL-MDS", "A1 packing + A2 aggregation + A3 generation", "No trained checkpoint", None, "No RL/SFT checkpoint exists", 1024, True),
}


def runtime_diagnostics() -> dict[str, Any]:
    torch_available = importlib.util.find_spec("torch") is not None
    transformers_available = importlib.util.find_spec("transformers") is not None
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "torch_installed": torch_available,
        "transformers_installed": transformers_available,
        "nvidia_smi": shutil.which("nvidia-smi"),
        "cuda_version": None,
        "gpu_model": None,
        "cuda_available": False,
        "gpu_count": 0,
        "device": "cpu",
        "gpu_total_memory_bytes": None,
        "execution_mode": "CPU-only",
    }
    if torch_available:
        import torch

        result["torch_version"] = torch.__version__
        result["cuda_version"] = torch.version.cuda
        result["cuda_available"] = bool(torch.cuda.is_available())
        result["gpu_count"] = int(torch.cuda.device_count())
        if result["cuda_available"]:
            result["device"] = "cuda"
            result["gpu_model"] = torch.cuda.get_device_name(0)
            result["gpu_total_memory_bytes"] = int(
                torch.cuda.get_device_properties(0).total_memory
            )
            result["execution_mode"] = "GPU"
    return result


def load_checkpoint(checkpoint: str | Path, device: str = "cpu",
                    local_files_only: bool = False,
                    revision: str | None = None):
    """Load a compatible seq2seq checkpoint from a local path or Hugging Face ID."""
    from transformers import AutoModelForSeq2SeqLM

    options: dict[str, Any] = {"local_files_only": local_files_only}
    if revision is not None:
        options["revision"] = revision
    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(checkpoint), **options
    )
    model.to(device)
    model.eval()
    return model


def model_configurations() -> list[dict[str, Any]]:
    return [asdict(spec) for spec in MODEL_SPECS.values()]


def validate_checkpoint(
    spec: ModelSpec,
    local_files_only: bool = True,
    *,
    probe: bool = False,
) -> dict[str, Any]:
    torch_available = importlib.util.find_spec("torch") is not None
    transformers_available = importlib.util.find_spec("transformers") is not None
    result = {
        "model": spec.model_id,
        "checkpoint": spec.checkpoint,
        "revision": spec.hub_revision,
        "provenance": (
            f"https://huggingface.co/{spec.checkpoint}/tree/{spec.hub_revision}"
            if spec.hub_revision else "No published trained checkpoint"
        ),
        "architecture": spec.architecture,
        "context_limit": spec.context_limit,
        "status": "Not Run",
        "loads": False,
        "parameter_count": None,
        "task_adaptation": spec.task_adaptation,
        "reason": (
            "Optional Torch/Transformers runtime is available, but the checkpoint "
            "has not been probed."
            if torch_available and transformers_available
            else "Torch and Transformers are required to load this checkpoint."
        ),
    }
    if spec.model_id == "MARL-MDS":
        result["status"] = "Not Run"
        result["reason"] = "No trained MARL-MDS checkpoint exists."
        return result
    if not probe:
        result["reason"] = (
            "Checkpoint loading was not requested; availability and parameter count "
            "remain Not Run."
        )
        return result
    if not torch_available or not transformers_available:
        result["status"] = "blocked"
        return result
    try:
        model = load_checkpoint(
            spec.checkpoint,
            local_files_only=local_files_only,
            revision=spec.hub_revision,
        )
    except (ImportError, OSError, ValueError) as exc:
        result["status"] = "blocked"
        result["reason"] = (
            f"Checkpoint load failed ({type(exc).__name__}): {exc}. "
            + ("Use an explicit online load to fetch the Hugging Face checkpoint."
               if local_files_only else "Verify the checkpoint ID and model compatibility.")
        )
        return result
    result.update({
        "status": "available",
        "loads": True,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "reason": (
            "Pretrained checkpoint loaded and parameter count measured; task adaptation "
            "status is described separately."
        ),
    })
    del model
    gc.collect()
    return result
