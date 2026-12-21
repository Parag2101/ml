"""Report the resolved training hardware profile."""
from __future__ import annotations

import importlib.util
import platform
import shutil
from typing import Any


def training_environment() -> dict[str, Any]:
    torch_installed = importlib.util.find_spec("torch") is not None
    transformers_installed = importlib.util.find_spec("transformers") is not None
    nvidia_smi_available = shutil.which("nvidia-smi") is not None
    result: dict[str, Any] = {
        "python_version": platform.python_version(),
        "torch_installed": torch_installed,
        "transformers_installed": transformers_installed,
        "nvidia_smi_available": nvidia_smi_available,
        "torch_version": None,
        "cuda_build": None,
        "cuda_available": False,
        "gpu_count": 0,
        "gpu_name": None,
        "gpu_total_memory_bytes": None,
        "device": "cpu",
        "execution_mode": "CPU-only",
    }
    if torch_installed:
        import torch

        result["torch_version"] = torch.__version__
        result["cuda_build"] = torch.version.cuda
        result["cuda_available"] = bool(torch.cuda.is_available())
        result["gpu_count"] = int(torch.cuda.device_count())
        if result["cuda_available"]:
            result["device"] = "cuda"
            result["gpu_name"] = torch.cuda.get_device_name(0)
            result["gpu_total_memory_bytes"] = int(
                torch.cuda.get_device_properties(0).total_memory
            )
            result["execution_mode"] = "GPU"
    result["gpu_status"] = (
        f"CUDA available: {result['gpu_name']}"
        if result["cuda_available"]
        else "CUDA unavailable; CPU execution selected"
    )
    return result
