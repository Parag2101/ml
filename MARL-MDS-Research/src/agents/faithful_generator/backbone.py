"""Optional Hugging Face encoder-decoder backbone and runtime diagnostics."""
from __future__ import annotations

import inspect
from typing import Any, Mapping, Sequence


class PretrainedBackendUnavailable(RuntimeError):
    """Optional model runtime is not installed; permits an explicit fallback."""


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {"device": "cpu", "cuda_available": False, "gpu_name": None}
    try:
        import torch
    except ImportError:
        info["torch_available"] = False
        return info
    info["torch_available"] = True
    info["cuda_available"] = bool(torch.cuda.is_available())
    if torch.cuda.is_available():
        info["device"] = "cuda"
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_total_bytes"] = int(torch.cuda.get_device_properties(0).total_memory)
        info["gpu_memory_allocated_bytes"] = int(torch.cuda.memory_allocated(0))
    return info


class TransformersSummarizerBackbone:
    """Seq2seq backbone supporting BART, PEGASUS, T5, and compatible checkpoints."""

    def __init__(self, model_name: str = "facebook/bart-large-cnn",
                 device: str = "auto", max_input_tokens: int = 1024,
                 mixed_precision: bool = True, local_files_only: bool = False) -> None:
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:
            raise PretrainedBackendUnavailable(
                "Install torch and transformers to load a pretrained encoder-decoder backbone."
            ) from exc
        self.torch = torch
        info = hardware_info()
        self.device = info["device"] if device == "auto" else device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=local_files_only)
        self.model.to(self.device)
        self.model.eval()
        self.model_name = model_name
        config_limit = getattr(self.model.config, "max_position_embeddings", None)
        tokenizer_limit = getattr(self.tokenizer, "model_max_length", None)
        practical = [n for n in (config_limit, tokenizer_limit, max_input_tokens)
                     if isinstance(n, int) and 0 < n < 1_000_000]
        self.max_input_tokens = min(practical) if practical else max_input_tokens
        self.mixed_precision = mixed_precision and self.device.startswith("cuda")

    def generate(self, context: str, max_output_tokens: int = 160,
                 min_output_tokens: int = 30, num_beams: int = 4,
                 do_sample: bool = False, seed: int = 0) -> str:
        torch = self.torch
        encoded = self.tokenizer(context, return_tensors="pt", truncation=False)
        input_count = int(encoded["input_ids"].shape[-1])
        if input_count > self.max_input_tokens:
            raise ValueError(
                f"Prepared evidence has {input_count} tokens; backbone limit is "
                f"{self.max_input_tokens}. Repack evidence; implicit truncation is disabled."
            )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        torch.manual_seed(seed)
        if self.device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        autocast = torch.autocast(device_type="cuda", dtype=torch.float16) if self.mixed_precision else _NullContext()
        with torch.inference_mode(), autocast:
            output = self.model.generate(
                **encoded, max_new_tokens=max_output_tokens,
                min_new_tokens=min(min_output_tokens, max_output_tokens),
                num_beams=num_beams, do_sample=do_sample,
            )
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()

    def diagnostics(self) -> dict[str, Any]:
        params = sum(parameter.numel() for parameter in self.model.parameters())
        return {
            "model_name": self.model_name,
            "parameter_count": params,
            "max_input_tokens": self.max_input_tokens,
            "device": self.device,
            "mixed_precision": self.mixed_precision,
            "gpu_memory_allocated_bytes": (
                int(self.torch.cuda.memory_allocated(0))
                if self.device.startswith("cuda") and self.torch.cuda.is_available() else None
            ),
            "generate_signature": str(inspect.signature(self.model.generate)),
        }


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: object) -> None:
        return None
