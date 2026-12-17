"""Report optional training runtime availability without importing ML frameworks."""
from __future__ import annotations

import importlib.util
import platform
import shutil
from typing import Any


def training_environment() -> dict[str, Any]:
    torch_installed = importlib.util.find_spec("torch") is not None
    transformers_installed = importlib.util.find_spec("transformers") is not None
    nvidia_smi_available = shutil.which("nvidia-smi") is not None
    return {
        "python_version": platform.python_version(),
        "torch_installed": torch_installed,
        "transformers_installed": transformers_installed,
        "nvidia_smi_available": nvidia_smi_available,
        "gpu_status": (
            "not verified; no torch runtime probe was run"
            if torch_installed or nvidia_smi_available
            else "not verified; torch and nvidia-smi are unavailable"
        ),
    }
