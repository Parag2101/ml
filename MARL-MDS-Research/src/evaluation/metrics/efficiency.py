"""Host and batch-comparable efficiency measurement helpers."""
from __future__ import annotations

import importlib.util
import platform
import shutil
import time
from typing import Any, Callable


def runtime_info() -> dict[str, Any]:
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": importlib.util.find_spec("torch") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "nvidia_smi": shutil.which("nvidia-smi"),
        "device": "cpu",
        "execution_mode": "CPU-only",
        "gpu_count": 0,
        "cuda_available": False,
        "gpu_name": None,
        "gpu_total_memory_bytes": None,
    }
    if result["torch"]:
        import torch

        result["cuda_available"] = bool(torch.cuda.is_available())
        if result["cuda_available"]:
            result["device"] = "cuda"
            result["execution_mode"] = "GPU"
            result["gpu_count"] = int(torch.cuda.device_count())
            result["gpu_name"] = torch.cuda.get_device_name(0)
            result["gpu_total_memory_bytes"] = int(
                torch.cuda.get_device_properties(0).total_memory
            )
    return result


def measure_latency(call: Callable[[], str], repeat: int = 1) -> dict[str, float]:
    if repeat <= 0:
        raise ValueError("repeat must be positive.")
    elapsed = []
    for _ in range(repeat):
        started = time.perf_counter()
        call()
        elapsed.append(time.perf_counter() - started)
    return {
        "mean_seconds": sum(elapsed) / len(elapsed),
        "minimum_seconds": min(elapsed),
        "maximum_seconds": max(elapsed),
    }
