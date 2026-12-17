"""Generation parameters and repeatable run configuration."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class GenerationConfig:
    model_name: str = "facebook/bart-large-cnn"
    max_input_tokens: int = 1024
    max_output_tokens: int = 160
    min_output_tokens: int = 30
    num_beams: int = 4
    do_sample: bool = False
    seed: int = 0
    device: str = "auto"
    mixed_precision: bool = True

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
