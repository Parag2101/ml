"""Host and batch-comparable efficiency measurement helpers."""
from __future__ import annotations

import importlib.util
import platform
import shutil
import time
from typing import Any, Callable


def runtime_info() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": importlib.util.find_spec("torch") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "nvidia_smi": shutil.which("nvidia-smi"),
    }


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
