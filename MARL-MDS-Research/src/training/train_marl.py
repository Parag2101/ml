"""Run a configured MARL trainer factory after verified-cluster data gating."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.check_training_data import audit_splits


def _resolve_factory(specification: str):
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("Factory must use the form 'python.module:callable'.")
    factory = getattr(importlib.import_module(module_name), attribute)
    if not callable(factory):
        raise TypeError(f"Configured training factory {specification!r} is not callable.")
    return factory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-factory", required=True,
                        help="Callable returning (MultiAgentTrainer, episode_count, device)")
    parser.add_argument("--config", type=Path, default=Path("configs/training_marl.yaml"))
    parser.add_argument("--train", type=Path, default=Path("data/multinews/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/multinews/validation.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/multinews/test.jsonl"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--report-dir", type=Path, default=Path("reports"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu-training", action="store_true")
    args = parser.parse_args()

    gate = audit_splits(
        args.train, args.validation, args.report_dir, args.test, args.manifest
    )
    if gate["status"] != "eligible":
        parser.exit(2, "MARL training blocked: no verified MDS-eligible split. "
                       f"See {args.report_dir / 'training_gate.md'}.\n")
    factory = _resolve_factory(args.agent_factory)
    import yaml
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        parser.error("MARL config must be a YAML mapping.")
    if not args.allow_cpu_training and not config.get("allow_cpu_training", False):
        import torch
        if not torch.cuda.is_available():
            parser.exit(
                2,
                "MARL training preflight blocked: CUDA is unavailable. "
                "Use --allow-cpu-training only for a bounded, explicitly labeled CPU run.\n",
            )
    trainer, episodes, device = factory(
        train_path=args.train, validation_path=args.validation, config=config
    )
    history = trainer.train(
        episodes=episodes, device=device,
        resume=args.resume or bool(config.get("resume", False)),
    )
    output = args.report_dir / "marl_training_history.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training history written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
