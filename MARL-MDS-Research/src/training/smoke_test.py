"""Run bounded CPU checks without claiming production SFT or MARL training."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from coordination.orchestrator import build_orchestrator
from evaluation.metrics.rouge_metrics import rouge_score
from reinforcement_learning.environment import (
    A1PackingEnvironment,
    A2AggregationEnvironment,
)
from reinforcement_learning.multi_agent_trainer import AgentTrainingSpec, MultiAgentTrainer
from reinforcement_learning.policy import build_actor_critic
from reinforcement_learning.ppo import PPOConfig
from training.check_training_data import audit_splits
from training.environment_info import training_environment


def _write_synthetic_fixture(root: Path) -> dict[str, Path]:
    source = root / "fixture_source.txt"
    source.write_text(
        "Synthetic smoke fixture only; not research data.",
        encoding="utf-8",
    )
    examples = {
        "train": (
            "train-1",
            "A city council approved a transit budget.",
            "City council approved transit funding.",
        ),
        "validation": (
            "validation-1",
            "A school board approved a library budget.",
            "School board approved library funding.",
        ),
        "test": (
            "test-1",
            "A parks board approved a playground budget.",
            "Parks board approved playground funding.",
        ),
    }
    split_paths = {}
    for split, (example_id, text, summary) in examples.items():
        path = root / f"{split}.jsonl"
        record = {
            "example_id": example_id,
            "cluster_id": f"cluster-{split}",
            "cluster_ground_truth": True,
            "split": split,
            "documents": [
                {
                    "document_id": f"{split}-a",
                    "source": "Synthetic A",
                    "date": "2026-01-01",
                    "text": text,
                },
                {
                    "document_id": f"{split}-b",
                    "source": "Synthetic B",
                    "date": "2026-01-02",
                    "text": text,
                },
            ],
            "reference_summary": summary,
        }
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        split_paths[split] = path
    manifest = {
        "source": "Synthetic smoke fixture only; not research data",
        "strict_group_disjoint": True,
        "source_files": {
            source.name: {
                "bytes": source.stat().st_size,
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        },
        "provenance": {
            "source_files_available": True,
            "source_file_hashes_verified": True,
            "source_provenance_verified": True,
            "license_verified": True,
            "cluster_structure_verified": True,
            "cluster_gold_verified": True,
        },
    }
    (root / "dataset_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return split_paths


class _UnavailableBackbone:
    def generate(self, *_: Any, **__: Any) -> str:
        from agents.faithful_generator.backbone import PretrainedBackendUnavailable

        raise PretrainedBackendUnavailable("Smoke test explicitly uses extractive fallback.")


def _read_first_record(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                return json.loads(line)
    raise ValueError(f"No records found in {path}.")


def _pipeline_result(example: dict[str, Any], seed: int) -> dict[str, Any]:
    pipeline = build_orchestrator({
        "seed": seed,
        "model": {"sentence_encoder": {"type": "hashing", "dimensions": 64}},
        "agent_a1": {"token_budget": 512},
        "agent_a2": {},
        "agent_a3": {
            "max_input_tokens": 512,
            "max_output_tokens": 64,
            "min_output_tokens": 1,
            "allow_extractive_fallback": True,
        },
    })
    pipeline.generator.backbone = _UnavailableBackbone()
    return pipeline.run(example)


def _run_tiny_seq2seq_update(temp_dir: Path, seed: int) -> dict[str, Any]:
    import torch
    from transformers import BartConfig, BartForConditionalGeneration

    torch.manual_seed(seed)
    config = BartConfig(
        vocab_size=64,
        d_model=32,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=64,
        decoder_ffn_dim=64,
        max_position_embeddings=32,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        decoder_start_token_id=2,
    )
    model = BartForConditionalGeneration(config)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    inputs = torch.tensor([[3, 4, 5, 2]])
    labels = torch.tensor([[6, 7, 2]])
    before = next(model.parameters()).detach().clone()
    loss = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                 labels=labels).loss
    if not torch.isfinite(loss):
        raise RuntimeError("Tiny seq2seq smoke loss is not finite.")
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    updated = not torch.equal(before, next(model.parameters()).detach())
    checkpoint_dir = temp_dir / "tiny-seq2seq"
    model.save_pretrained(checkpoint_dir)
    return {
        "loss": float(loss.detach()),
        "gradient_norm": float(gradient_norm),
        "parameters_updated": updated,
        "checkpoint_saved": (checkpoint_dir / "config.json").is_file()
        and any(checkpoint_dir.glob("*.safetensors")),
        "checkpoint_type": "randomly_initialized_tiny_bart_smoke_only",
    }


def _run_policy_update(pipeline_result: dict[str, Any], temp_dir: Path,
                       seed: int) -> dict[str, Any]:
    import torch

    torch.manual_seed(seed)
    pack_policy = build_actor_critic(4, 3, hidden_dim=16, device="cpu")
    aggregate_policy = build_actor_critic(3, 2, hidden_dim=16, device="cpu")
    policies = {"A1": pack_policy, "A2": aggregate_policy}
    optimizers = {
        agent: torch.optim.Adam(policy.parameters(), lr=1e-2)
        for agent, policy in policies.items()
    }
    initial = {
        agent: [parameter.detach().clone() for parameter in policy.parameters()]
        for agent, policy in policies.items()
    }
    candidates = [{
        "sentence_id": "smoke-sentence",
        "document_id": "smoke-document",
        "text": pipeline_result["generation"]["summary"],
        "token_count": 4,
    }]
    agents = {
        "A1": AgentTrainingSpec(
            policy=pack_policy,
            optimizer=optimizers["A1"],
            environment_factory=lambda: A1PackingEnvironment(
                "smoke-train-example", candidates, 8,
                terminal_reward=lambda selected: float(bool(selected)),
            ),
            observation_encoder=lambda state: np.asarray([
                state.coverage,
                state.remaining_budget / max(state.token_budget, 1),
                state.candidate_index / max(state.candidate_count, 1),
                state.redundancy,
            ], dtype=np.float32),
        ),
        "A2": AgentTrainingSpec(
            policy=aggregate_policy,
            optimizer=optimizers["A2"],
            environment_factory=lambda: A2AggregationEnvironment(
                "smoke-train-example",
                [{"left_sentence_id": "left", "right_sentence_id": "right"}],
                terminal_reward=lambda decisions: float(bool(decisions)),
            ),
            observation_encoder=lambda state: np.asarray([
                state.pair_index / max(state.pair_count, 1),
                state.pair_count,
                float(state.conflict_candidate),
            ], dtype=np.float32),
        ),
    }
    checkpoint = temp_dir / "synthetic-marl-smoke.pt"
    trainer = MultiAgentTrainer(
        agents,
        algorithm="ppo",
        ppo_config=PPOConfig(epochs=1),
        checkpoint_path=checkpoint,
        shared_reward=lambda _: float(
            pipeline_result["reward_components"]["rouge_l"]
        ),
    )
    history = trainer.train(episodes=1, device="cpu")
    changed = {
        agent: any(
            not torch.equal(old, current.detach())
            for old, current in zip(initial[agent], policies[agent].parameters())
        )
        for agent in policies
    }
    return {
        "episodes_completed": len(history),
        "history": history,
        "policies_updated": changed,
        "checkpoint_saved": checkpoint.is_file() and checkpoint.stat().st_size > 0,
        "checkpoint_type": "synthetic_policy_smoke_not_trained_marl_mds",
    }


def run_smoke(train: Path, validation: Path, test: Path, output_dir: Path,
              seed: int) -> dict[str, Any]:
    gate = audit_splits(train, validation, output_dir, test)
    if gate["status"] != "eligible":
        raise RuntimeError(f"Smoke test blocked by training/data gate: {output_dir}")
    example = _read_first_record(train)
    pipeline_result = _pipeline_result(example, seed)
    metrics = rouge_score(
        pipeline_result["generation"]["summary"],
        example["reference_summary"],
    )
    with tempfile.TemporaryDirectory(prefix="marl-mds-smoke-") as directory:
        temp_dir = Path(directory)
        seq2seq = _run_tiny_seq2seq_update(temp_dir, seed)
        policy = _run_policy_update(pipeline_result, temp_dir, seed)
    return {
        "status": "smoke_passed",
        "evaluation_status": "smoke_only_not_benchmark",
        "benchmark_eligible": False,
        "smoke_test_executed": True,
        "experiment_executed": False,
        "training_started": False,
        "trained_marl_mds": False,
        "smoke_artifacts_retained": False,
        "dataset_gate": {
            "status": gate["status"],
            "provenance": gate["dataset_provenance"],
            "contamination": gate.get("contamination", {}),
        },
        "dataset_example": example["example_id"],
        "runtime": training_environment(),
        "pipeline": {
            "generation_mode": pipeline_result["generation"]["generation_mode"],
            "summary": pipeline_result["generation"]["summary"],
            "reward_components": pipeline_result["reward_components"],
            "rouge": metrics,
        },
        "tiny_seq2seq_update": seq2seq,
        "synthetic_marl_policy_update": policy,
        "limitations": [
            "Smoke outputs and ROUGE are engineering checks, not research metrics.",
            "Benchmark eligibility is false even when a test fixture passes its gate.",
            "The seq2seq model is randomly initialized and intentionally tiny.",
            "PPO updates use synthetic A1/A2 smoke environments and do not train the production MDS policies.",
            "The extractive pipeline output is smoke evidence, not a benchmark result.",
            "Smoke checkpoints are temporary and deleted when the run exits.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/multinews/train.jsonl"))
    parser.add_argument("--validation", type=Path,
                        default=Path("data/multinews/validation.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/multinews/test.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/multinews"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--synthetic-fixture",
        action="store_true",
        help="Use a tiny verified synthetic fixture; outputs are smoke-only.",
    )
    args = parser.parse_args()
    if args.synthetic_fixture:
        with tempfile.TemporaryDirectory(prefix="marl-mds-smoke-fixture-") as directory:
            fixture = _write_synthetic_fixture(Path(directory))
            result = run_smoke(
                fixture["train"],
                fixture["validation"],
                fixture["test"],
                args.output_dir,
                args.seed,
            )
    else:
        result = run_smoke(
            args.train, args.validation, args.test, args.output_dir, args.seed
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "smoke_test_report.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Smoke report written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
