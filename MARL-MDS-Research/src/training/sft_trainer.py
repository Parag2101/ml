"""Configurable Hugging Face seq2seq SFT trainer with dynamic padding."""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from rewards.rouge_reward import RougeReward
from training.environment_info import training_environment
from training.jsonl_dataset import DatasetGateError, IndexedJsonlDataset
from training.provenance import inspect_dataset_provenance
from training.training_metrics import CsvMetricsLogger
from evaluation.contamination import contamination


@dataclass(frozen=True)
class SFTConfig:
    model_name: str
    train_path: Path
    validation_path: Path
    output_dir: Path
    dataset_manifest_path: Path | None = None
    revision: str | None = None
    test_path: Path | None = None
    mode: str = "mds"
    seed: int = 13
    learning_rate: float = 3e-5
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_gradient_norm: float = 1.0
    epochs: int = 3
    max_input_tokens: int = 1024
    max_target_tokens: int = 160
    checkpoint_every_steps: int = 500
    early_stopping_patience: int = 2
    mixed_precision: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 0
    generation_eval_limit: int | None = None
    compute_bertscore: bool = False
    allow_cpu_training: bool = False
    local_files_only: bool = True

    def validate(self) -> None:
        if self.mode not in {"mds", "single_document_sft"}:
            raise ValueError("mode must be 'mds' or explicit 'single_document_sft'.")
        if self.learning_rate <= 0 or min(self.weight_decay, self.max_gradient_norm) < 0:
            raise ValueError("Learning rate must be positive; decay and gradient norm cannot be negative.")
        if min(self.batch_size, self.gradient_accumulation_steps, self.epochs,
               self.max_input_tokens, self.max_target_tokens) <= 0:
            raise ValueError("Batch, accumulation, epoch and token-limit values must be positive.")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio must be in [0,1).")
        if self.early_stopping_patience <= 0 or self.checkpoint_every_steps < 0:
            raise ValueError("Patience must be positive and checkpoint interval non-negative.")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")
        if self.generation_eval_limit is not None and self.generation_eval_limit <= 0:
            raise ValueError("generation_eval_limit must be positive when provided.")


def _serialize_documents(example: Mapping[str, Any]) -> str:
    return "\n\n".join(
        "\n".join(filter(None, (
            f"[document={document['document_id']}]",
            f"[source={document.get('source')}]" if document.get("source") else "",
            f"[date={document.get('date')}]" if document.get("date") else "",
            f"[headline={document.get('headline')}]" if document.get("headline") else "",
            str(document["text"]),
        )))
        for document in example["documents"]
    )


def _tokenize_batch(tokenizer, source_texts: Sequence[str],
                    targets: Sequence[str], config: SFTConfig
                    ) -> tuple[dict[str, Any], dict[str, Any], int, int]:
    source_lengths = [
        len(ids)
        for ids in tokenizer(source_texts, truncation=False)["input_ids"]
    ]
    target_lengths = [
        len(ids)
        for ids in tokenizer(text_target=targets, truncation=False)["input_ids"]
    ]
    model_inputs = tokenizer(
        source_texts, padding=True, truncation=True,
        max_length=config.max_input_tokens, return_tensors="pt",
    )
    target_inputs = tokenizer(
        text_target=targets, padding=True, truncation=True,
        max_length=config.max_target_tokens, return_tensors="pt",
    )
    return (
        model_inputs,
        target_inputs,
        sum(length > config.max_input_tokens for length in source_lengths),
        sum(length > config.max_target_tokens for length in target_lengths),
    )


class SFTTrainer:
    """Supervised fine-tuning with validation-only checkpoint selection.

    Dataset/schema and contamination gates run before model loading. Tokenizer
    truncation is explicit and the number of affected examples is recorded.
    """

    def __init__(self, config: SFTConfig, logger=None) -> None:
        config.validate()
        self.config = config
        self.logger = logger

    def run(self) -> dict[str, Any]:
        # Inspect actual splits first; invalid MDS data fails before importing torch
        # or downloading a pretrained checkpoint.
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        run_config = asdict(self.config)
        for key, value in run_config.items():
            if isinstance(value, Path):
                run_config[key] = str(value)
        (self.config.output_dir / "run_config.json").write_text(
            json.dumps(run_config, indent=2), encoding="utf-8"
        )
        manifest_path = (
            self.config.dataset_manifest_path
            or self.config.train_path.parent / "dataset_manifest.json"
        )
        provenance = inspect_dataset_provenance(
            manifest_path, require_clusters=self.config.mode == "mds"
        )
        datasets = {}
        split_failures = {}
        for split, path in (
            ("train", self.config.train_path),
            ("validation", self.config.validation_path),
        ):
            try:
                datasets[split] = IndexedJsonlDataset(path, split, self.config.mode)
            except DatasetGateError as exc:
                split_failures[split] = {
                    "error": str(exc),
                    "scan": exc.scan.as_dict() if exc.scan else None,
                }
        blockers = dict(split_failures)
        if not provenance["verified"]:
            blockers["dataset_provenance"] = {
                "error": "Source provenance and required dataset evidence are unverified.",
                "blockers": provenance["blockers"],
            }
        runtime = training_environment()
        if not runtime["cuda_available"] and not self.config.allow_cpu_training:
            blockers["hardware"] = {
                "error": (
                    "CUDA is unavailable. For a deliberately bounded CPU run, "
                    "set allow_cpu_training=true; do not use this for full-scale training."
                )
            }
        if blockers:
            gate_result = {
                "status": "blocked",
                "mode": self.config.mode,
                "training_started": False,
                "training_progress": {
                    "epochs_completed": 0,
                    "episodes_completed": 0,
                    "fraction_of_training_completed": 0.0,
                },
                "execution_environment": runtime,
                "dataset_provenance": provenance,
                "blockers": blockers,
                "splits": split_failures,
            }
            (self.config.output_dir / "training_blocked.json").write_text(
                json.dumps(gate_result, indent=2), encoding="utf-8"
            )
            raise DatasetGateError(
                f"Training preflight failed; see "
                f"{self.config.output_dir / 'training_blocked.json'}."
            )
        if self.config.test_path is not None:
            try:
                overlap = contamination(
                    self.config.train_path,
                    self.config.validation_path,
                    self.config.test_path,
                )
            except (OSError, json.JSONDecodeError) as exc:
                gate_result = {
                    "status": "blocked",
                    "mode": self.config.mode,
                    "training_started": False,
                    "contamination_error": f"{type(exc).__name__}: {exc}",
                }
                (self.config.output_dir / "training_blocked.json").write_text(
                    json.dumps(gate_result, indent=2), encoding="utf-8"
                )
                raise DatasetGateError(
                    f"Split contamination gate failed; see "
                    f"{self.config.output_dir / 'training_blocked.json'}."
                ) from exc
            if overlap["contamination_detected"]:
                gate_result = {
                    "status": "blocked",
                    "mode": self.config.mode,
                    "training_started": False,
                    "contamination": overlap,
                }
                (self.config.output_dir / "training_blocked.json").write_text(
                    json.dumps(gate_result, indent=2), encoding="utf-8"
                )
                raise DatasetGateError(
                    f"Split contamination detected; training refused. See "
                    f"{self.config.output_dir / 'training_blocked.json'}."
                )
        train_data, validation_data = datasets["train"], datasets["validation"]
        return self._train(train_data, validation_data)

    def _train(self, train_data, validation_data) -> dict[str, Any]:
        try:
            import torch
            from torch.utils.data import DataLoader
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup
        except ImportError as exc:
            raise RuntimeError(
                "Install torch and transformers only after dataset eligibility is confirmed."
            ) from exc
        config = self.config
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.manual_seed_all(config.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        device = torch.device("cuda" if use_cuda else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_name, revision=config.revision,
            local_files_only=config.local_files_only,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            config.model_name, revision=config.revision,
            local_files_only=config.local_files_only,
        )
        model.to(device)
        if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must define a pad token for dynamic batching.")

        def collate(examples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            source_texts = [_serialize_documents(example) for example in examples]
            targets = [str(example["reference_summary"]) for example in examples]
            (
                model_inputs,
                target_inputs,
                truncated_inputs,
                truncated_targets,
            ) = _tokenize_batch(
                tokenizer, source_texts, targets, config,
            )
            labels = target_inputs["input_ids"].clone()
            labels[target_inputs["attention_mask"] == 0] = -100
            return {
                "input_ids": model_inputs["input_ids"],
                "attention_mask": model_inputs["attention_mask"],
                "labels": labels,
                "example_ids": [str(e["example_id"]) for e in examples],
                "truncated_input_examples": truncated_inputs,
                "truncated_target_examples": truncated_targets,
            }

        generator = torch.Generator()
        generator.manual_seed(config.seed)
        train_loader = DataLoader(
            train_data, batch_size=config.batch_size, shuffle=True,
            num_workers=config.num_workers, collate_fn=collate,
            generator=generator,
        )
        validation_loader = DataLoader(
            validation_data, batch_size=config.batch_size, shuffle=False,
            num_workers=config.num_workers, collate_fn=collate,
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        updates_per_epoch = math.ceil(len(train_loader) / config.gradient_accumulation_steps)
        total_updates = updates_per_epoch * config.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(total_updates * config.warmup_ratio), total_updates
        )
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda and config.mixed_precision)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        metrics = CsvMetricsLogger(config.output_dir / "training_metrics.csv")
        best_validation_loss, stale_epochs, step = float("inf"), 0, 0
        history = []
        for epoch in range(config.epochs):
            model.train()
            running, examples_seen = 0.0, 0
            truncated_inputs, truncated_targets = 0, 0
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            for batch_index, batch in enumerate(train_loader):
                truncated_inputs += batch.pop("truncated_input_examples")
                truncated_targets += batch.pop("truncated_target_examples")
                batch = {key: value.to(device) if torch.is_tensor(value) else value
                         for key, value in batch.items()}
                with torch.cuda.amp.autocast(enabled=use_cuda and config.mixed_precision):
                    output = model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    loss = output.loss
                scaler.scale(loss / config.gradient_accumulation_steps).backward()
                pending += 1
                running += float(loss.detach()) * len(batch["example_ids"])
                examples_seen += len(batch["example_ids"])
                is_update = pending == config.gradient_accumulation_steps or batch_index + 1 == len(train_loader)
                if is_update:
                    if pending != config.gradient_accumulation_steps:
                        correction = config.gradient_accumulation_steps / pending
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                parameter.grad.mul_(correction)
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_gradient_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    pending = 0
                    step += 1
                    if config.checkpoint_every_steps and step % config.checkpoint_every_steps == 0:
                        self._save_checkpoint(model, tokenizer, optimizer, scheduler, step,
                                              config.output_dir / f"step-{step}")
            train_loss = running / max(examples_seen, 1)
            validation_metrics = self._evaluate(
                model, tokenizer, validation_loader, device, config,
            )
            row = {
                "epoch": epoch + 1, "step": step, "train_loss": train_loss,
                "input_examples_truncated": truncated_inputs,
                "target_examples_truncated": truncated_targets,
                **validation_metrics,
                "learning_rate": scheduler.get_last_lr()[0],
                "gpu_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device))
                if use_cuda else None,
            }
            metrics.write(row)
            history.append(row)
            if validation_metrics["validation_loss"] < best_validation_loss:
                best_validation_loss, stale_epochs = validation_metrics["validation_loss"], 0
                self._save_checkpoint(model, tokenizer, optimizer, scheduler, step,
                                      config.output_dir / "best")
            else:
                stale_epochs += 1
            if stale_epochs >= config.early_stopping_patience:
                break
        result = {
            "epochs_completed": len(history),
            "steps_completed": step,
            "train_examples": len(train_data),
            "validation_examples": len(validation_data),
            "best_validation_loss": best_validation_loss,
            "checkpoint": str(config.output_dir / "best"),
            "mode": config.mode,
            "model": config.model_name,
            "revision": config.revision,
            "seed": config.seed,
            "device": str(device),
            "execution_environment": training_environment(),
            "train_scan": train_data.scan.as_dict(),
            "validation_scan": validation_data.scan.as_dict(),
            "history": history,
            "rl_trained": False,
        }
        (config.output_dir / "sft_result.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        return result

    def _evaluate(self, model, tokenizer, loader, device, config) -> dict[str, Any]:
        import torch
        from rewards.rouge_reward import RougeReward

        model.eval()
        loss_sum, count, generated_count = 0.0, 0, 0
        truncated_inputs, truncated_targets = 0, 0
        predictions, references = [], []
        rouge = RougeReward()
        with torch.inference_mode():
            for batch in loader:
                truncated_inputs += batch["truncated_input_examples"]
                truncated_targets += batch["truncated_target_examples"]
                batch = {key: value.to(device) if torch.is_tensor(value) else value
                         for key, value in batch.items()}
                output = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                size = len(batch["example_ids"])
                loss_sum += float(output.loss) * size
                count += size
                remaining = (
                    config.generation_eval_limit - generated_count
                    if config.generation_eval_limit else size
                )
                generation_size = min(size, max(remaining, 0))
                if generation_size:
                    generated = model.generate(
                        input_ids=batch["input_ids"][:generation_size],
                        attention_mask=batch["attention_mask"][:generation_size],
                        max_new_tokens=config.max_target_tokens, do_sample=False,
                    )
                    predictions.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
                    safe_labels = batch["labels"][:generation_size].masked_fill(
                        batch["labels"][:generation_size] == -100, tokenizer.pad_token_id
                    )
                    references.extend(
                        tokenizer.batch_decode(safe_labels, skip_special_tokens=True)
                    )
                    generated_count += generation_size
        rouge_values = [rouge.compute(prediction, reference) for prediction, reference
                        in zip(predictions, references)]
        result: dict[str, Any] = {
            "validation_loss": loss_sum / max(count, 1),
            "validation_examples_evaluated": count,
            "generation_examples_evaluated": generated_count,
            "input_examples_truncated": truncated_inputs,
            "target_examples_truncated": truncated_targets,
            "rouge1": float(np.mean([item["rouge1"] for item in rouge_values])) if rouge_values else None,
            "rouge2": float(np.mean([item["rouge2"] for item in rouge_values])) if rouge_values else None,
            "rougeL": float(np.mean([item["rougeL"] for item in rouge_values])) if rouge_values else None,
            "bertscore_f1": None,
        }
        if config.compute_bertscore and predictions:
            from rewards.semantic_reward import SemanticReward
            semantic = SemanticReward(device=str(device))
            scores = [semantic.compute(prediction, reference)
                      for prediction, reference in zip(predictions, references)]
            result["bertscore_f1"] = float(np.mean(scores))
        return result

    @staticmethod
    def _save_checkpoint(model, tokenizer, optimizer, scheduler, step: int, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("torch disappeared while saving checkpoint.") from exc
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "global_step": step,
        }, path / "training_state.pt")
