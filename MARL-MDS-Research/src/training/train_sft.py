"""Run gated supervised fine-tuning from validated JSONL splits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.jsonl_dataset import DatasetGateError
from training.sft_trainer import SFTConfig, SFTTrainer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional YAML defaults file")
    parser.add_argument("--model", help="Hugging Face seq2seq model ID or path")
    parser.add_argument("--revision", help="Pinned Hugging Face model revision")
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=("mds", "single_document_sft"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--max-target-tokens", type=int)
    parser.add_argument("--generation-eval-limit", type=int)
    parser.add_argument("--compute-bertscore", action="store_true")
    known, _ = parser.parse_known_args()
    if known.config:
        import yaml
        values = yaml.safe_load(known.config.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            parser.error("Training config must be a YAML mapping.")
        parser.set_defaults(**values)
    args = parser.parse_args()
    if not args.model:
        parser.error("Specify --model or set model in --config.")
    config = SFTConfig(
        model_name=args.model,
        revision=args.revision,
        train_path=args.train or Path("data/multinews/train.jsonl"),
        validation_path=args.validation or Path("data/multinews/validation.jsonl"),
        test_path=args.test,
        output_dir=args.output_dir or Path("outputs/training/sft"),
        mode=args.mode or "mds",
        seed=args.seed if args.seed is not None else 13,
        epochs=args.epochs if args.epochs is not None else 3,
        batch_size=args.batch_size if args.batch_size is not None else 2,
        max_input_tokens=(
            args.max_input_tokens if args.max_input_tokens is not None else 1024
        ),
        max_target_tokens=(
            args.max_target_tokens if args.max_target_tokens is not None else 160
        ),
        generation_eval_limit=args.generation_eval_limit,
        compute_bertscore=args.compute_bertscore,
    )
    try:
        result = SFTTrainer(config).run()
    except DatasetGateError as exc:
        parser.exit(2, f"{exc}\n")
    print(f"SFT completed: {result['epochs_completed']} epochs; "
          f"best validation loss={result['best_validation_loss']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
