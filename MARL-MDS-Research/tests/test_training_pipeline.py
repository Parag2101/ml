import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from reinforcement_learning.credit_assignment import (
    assign_episode_team_reward,
    assign_team_and_local_rewards,
)
from reinforcement_learning.environment import A3GenerationEnvironment
from training.check_training_data import audit_splits
from training.jsonl_dataset import DatasetGateError, IndexedJsonlDataset, scan_jsonl
from training.sft_trainer import SFTConfig, SFTTrainer, _tokenize_batch


def _record(document_text="Article text.", split="train", verified=False, documents=1):
    return {
        "example_id": "example-1",
        "cluster_id": "event-1" if verified else None,
        "cluster_ground_truth": verified,
        "documents": [
            {"document_id": f"doc-{index}", "text": document_text}
            for index in range(documents)
        ],
        "reference_summary": "Reference summary.",
        "split": split,
    }


def test_invalid_document_text_is_counted_not_raised(tmp_path):
    path = tmp_path / "train.jsonl"
    invalid = _record(document_text=12)
    valid = _record()
    path.write_text(
        json.dumps(invalid) + "\n" + json.dumps(valid) + "\n",
        encoding="utf-8",
    )

    scan = scan_jsonl(path, "train", mode="single_document_sft")

    assert scan.rows_seen == 2
    assert scan.usable_rows == 1
    assert scan.skip_reasons["invalid_document"] == 1
    assert IndexedJsonlDataset(path, "train", "single_document_sft")[0]["example_id"] == "example-1"


def test_mds_gate_rejects_unverified_cluster_and_preserves_scan(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(json.dumps(_record(documents=2)) + "\n", encoding="utf-8")

    with pytest.raises(DatasetGateError) as error:
        scan_jsonl(path, "train", mode="mds")

    assert error.value.scan.rows_seen == 1
    assert error.value.scan.usable_rows == 0
    assert error.value.scan.skip_reasons["not_multi_document"] == 0
    assert error.value.scan.skip_reasons["missing_cluster_id"] == 1


def test_verified_multi_document_record_passes_mds_gate(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text(
        json.dumps(_record(verified=True, documents=2)) + "\n",
        encoding="utf-8",
    )

    scan = scan_jsonl(path, "train", mode="mds")

    assert scan.usable_rows == 1
    assert scan.skip_reasons == {}


def test_credit_assignment_mixes_local_and_team_rewards():
    actual = assign_team_and_local_rewards(
        team_rewards=[1.0, -1.0],
        local_rewards={"A1": [0.0, 0.5], "A2": [1.0, 0.0]},
        local_weight=0.25,
    )

    assert actual == {"A1": [0.75, -0.625], "A2": [1.0, -0.75]}


def test_credit_assignment_rejects_misaligned_reward_sequences():
    with pytest.raises(ValueError, match="local rewards"):
        assign_team_and_local_rewards([1.0], {"A1": [0.0, 0.5]})


def test_episode_team_reward_is_mixed_into_each_agent_trajectory():
    actual = assign_episode_team_reward(
        team_reward=2.0,
        local_rewards={"A1": [0.0, 1.0], "A2": [-1.0]},
        local_weight=0.25,
    )

    assert actual == {"A1": [1.5, 1.75], "A2": [1.25]}


def test_training_gate_reports_both_mds_and_single_document_eligibility(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text(json.dumps(_record()) + "\n", encoding="utf-8")
    validation.write_text(
        json.dumps(_record(split="validation")) + "\n",
        encoding="utf-8",
    )

    result = audit_splits(train, validation, tmp_path / "reports")

    assert result["status"] == "blocked"
    assert result["modes"]["mds"]["train"]["scan"]["usable_rows"] == 0
    assert result["modes"]["single_document_sft"]["train"]["usable_rows"] == 1
    assert (tmp_path / "reports" / "training_gate.md").is_file()


def test_training_gate_blocks_cross_split_contamination(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    train.write_text(
        json.dumps(_record("Train source.", verified=True, documents=2)) + "\n",
        encoding="utf-8",
    )
    validation.write_text(
        json.dumps(_record("Validation source.", split="validation",
                           verified=True, documents=2)) + "\n",
        encoding="utf-8",
    )
    test.write_text(
        json.dumps(_record("Train source.", split="test",
                           verified=True, documents=2)) + "\n",
        encoding="utf-8",
    )

    result = audit_splits(train, validation, tmp_path / "reports", test)

    assert result["status"] == "blocked"
    assert result["contamination"]["contamination_detected"] is True
    assert result["contamination"]["train_test_overlap"] > 0


def test_sft_preflight_reports_provenance_and_cpu_blockers(tmp_path, monkeypatch):
    import training.sft_trainer as sft_module

    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text(json.dumps(_record()) + "\n", encoding="utf-8")
    validation.write_text(
        json.dumps(_record(split="validation")) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(
        sft_module,
        "training_environment",
        lambda: {
            "cuda_available": False,
            "device": "cpu",
            "gpu_status": "CUDA unavailable; CPU execution selected",
        },
    )
    config = SFTConfig(
        model_name="test-model",
        train_path=train,
        validation_path=validation,
        output_dir=tmp_path / "output",
        dataset_manifest_path=tmp_path / "missing_manifest.json",
        mode="single_document_sft",
    )

    with pytest.raises(DatasetGateError):
        SFTTrainer(config).run()

    blocked = json.loads(
        (tmp_path / "output" / "training_blocked.json").read_text(encoding="utf-8")
    )
    assert blocked["training_started"] is False
    assert "dataset_provenance" in blocked["blockers"]
    assert "hardware" in blocked["blockers"]
    assert blocked["splits"] == {}


def test_sft_tokenizer_truncates_and_counts_long_inputs(tmp_path):
    class Tokenizer:
        def __init__(self):
            self.truncation_calls = []

        def __call__(self, texts=None, text_target=None, truncation=False,
                     max_length=None, **kwargs):
            content = text_target if text_target is not None else texts
            sequences = [list(range(len(text.split()))) for text in content]
            if truncation:
                self.truncation_calls.append(max_length)
                sequences = [sequence[:max_length] for sequence in sequences]
            return {"input_ids": sequences}

    tokenizer = Tokenizer()
    config = SFTConfig(
        model_name="test-model",
        train_path=tmp_path / "train.jsonl",
        validation_path=tmp_path / "validation.jsonl",
        output_dir=tmp_path / "output",
        max_input_tokens=5,
        max_target_tokens=3,
    )

    inputs, targets, truncated_inputs, truncated_targets = _tokenize_batch(
        tokenizer,
        ["one two three four five six"],
        ["one two three four"],
        config,
    )

    assert len(inputs["input_ids"][0]) == 5
    assert len(targets["input_ids"][0]) == 3
    assert (truncated_inputs, truncated_targets) == (1, 1)
    assert tokenizer.truncation_calls == [5, 3]


def test_generation_environment_rejects_non_finite_reward():
    environment = A3GenerationEnvironment(
        example_id="example-1",
        eos_token_id=2,
        max_length=4,
        terminal_reward=lambda _: float("nan"),
    )

    with pytest.raises(ValueError, match="finite value"):
        environment.step(2)


def test_generation_environment_exposes_action_mask_for_rollouts():
    environment = A3GenerationEnvironment(
        example_id="example-1",
        eos_token_id=2,
        max_length=4,
        terminal_reward=lambda _: 0.5,
        action_vocab_size=3,
    )

    state = environment.reset()

    assert state.action_mask == (True, True, True)
