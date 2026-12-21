import json
import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from evaluation.contamination import contamination
from evaluation.inference import (
    EvaluationGateError,
    InferenceRecorder,
    validate_newsumm_test_gate,
)
from evaluation.metrics.coherence import coherence_proxy
from evaluation.metrics.compression_ratio import compression_ratio, length_deviation
from evaluation.metrics.coverage_metrics import numerical_fact_preservation
from evaluation.metrics.rouge_metrics import rouge_score
from evaluation.metrics.redundancy import redundancy_ratio, repetition_rate
from evaluation.statistical.bootstrap import paired_bootstrap
from evaluation.statistical.effect_size import cohens_dz
from evaluation.statistical.significance import holm_bonferroni, paired_permutation


def test_newsumm_test_gate_is_blocked(tmp_path):
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({
        "example_id": "1",
        "documents": [{"text": "Article"}],
        "reference_summary": "Summary",
        "cluster_id": None,
    }) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "cluster_id": None,
        "cluster_ground_truth": False,
    }), encoding="utf-8")

    result = validate_newsumm_test_gate(test, manifest)

    assert result["status"] == "blocked"
    assert result["mds_evaluation_valid"] is False


def test_newsumm_gate_refuses_claimed_cluster_ground_truth(tmp_path):
    test = tmp_path / "test.jsonl"
    test.write_text("{}\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "cluster_id": "event-1",
        "cluster_ground_truth": True,
    }), encoding="utf-8")

    with pytest.raises(EvaluationGateError):
        validate_newsumm_test_gate(test, manifest)


def test_verified_mds_gate_rejects_wrong_split_and_missing_reference(tmp_path):
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({
        "example_id": "1",
        "cluster_id": "event-1",
        "cluster_ground_truth": True,
        "documents": [{"text": "Article one"}, {"text": "Article two"}],
        "split": "validation",
    }) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "strict_group_disjoint": True,
        "source": "verified MDS",
    }), encoding="utf-8")

    result = validate_newsumm_test_gate(test, manifest)

    assert result["status"] == "blocked"
    assert result["mds_evaluation_valid"] is False
    assert result["wrong_split_rows"] == 1
    assert result["missing_reference_rows"] == 1


def test_verified_mds_gate_blocks_unverified_source_provenance(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("source bytes", encoding="utf-8")
    test = tmp_path / "test.jsonl"
    test.write_text(json.dumps({
        "example_id": "1",
        "cluster_id": "event-1",
        "cluster_ground_truth": True,
        "documents": [{"text": "Article one"}, {"text": "Article two"}],
        "reference_summary": "Reference",
        "split": "test",
    }) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "strict_group_disjoint": True,
        "source": "prepared test data",
        "source_files": {
            source.name: {
                "bytes": source.stat().st_size,
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        },
        "provenance": {
            "source_files_available": True,
            "source_file_hashes_verified": True,
            "source_provenance_verified": False,
            "license_verified": False,
            "cluster_structure_verified": False,
            "cluster_gold_verified": False,
        },
    }), encoding="utf-8")

    result = validate_newsumm_test_gate(test, manifest)

    assert result["status"] == "blocked"
    assert result["mds_evaluation_valid"] is False
    assert result["source_provenance"]["source_file_hashes_match"] is True
    assert result["source_provenance"]["verified"] is False


def test_inference_recorder_limits_attempts_and_reports_truncation(tmp_path):
    examples = iter([
        {"example_id": "fail", "documents": [], "reference_summary": "Reference"},
        {"example_id": "ok", "documents": [{"text": "source"}], "reference_summary": "Reference"},
        {"example_id": "not-attempted", "documents": [], "reference_summary": "Reference"},
    ])
    recorder = InferenceRecorder(tmp_path / "predictions.jsonl")
    result = recorder.run(
        "model",
        "dataset",
        examples,
        lambda item: (
            (_ for _ in ()).throw(RuntimeError("expected test failure"))
            if item["example_id"] == "fail"
            else {"prediction": "Generated summary", "truncated": True,
                  "truncation_reason": "context limit"}
        ),
        limit=2,
    )
    saved = [json.loads(line) for line in
             (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]

    assert result["attempted"] == 2
    assert result["processed"] == 1
    assert result["failed"] == result["missing_predictions"] == 1
    assert result["truncation_rate"] == 1.0
    assert len(saved) == 2
    assert saved[0]["status"] == "failed"
    assert saved[1]["truncated"] is True


def test_inference_recorder_rejects_non_positive_limit(tmp_path):
    recorder = InferenceRecorder(tmp_path / "predictions.jsonl")
    with pytest.raises(ValueError, match="limit must be positive"):
        recorder.run("model", "dataset", iter(()), lambda _: "summary", limit=0)


def test_exact_rouge_is_measured():
    score = rouge_score("the cat sat", "the cat sat")
    assert score["rouge1_f1"] == 1.0
    assert score["rouge2_f1"] == 1.0
    assert score["rougeL_f1"] == 1.0
    assert score["rougeLsum_f1"] == 1.0


def test_rouge_lsum_overlap_does_not_double_count_repeated_tokens():
    score = rouge_score("same same. same same.", "same")

    assert 0.0 <= score["rougeLsum_p"] <= 1.0
    assert 0.0 <= score["rougeLsum_r"] <= 1.0
    assert 0.0 <= score["rougeLsum_f1"] <= 1.0


def test_quality_metrics_handle_empty_and_repeated_text():
    assert compression_ratio("one two three", "") == 0.0
    assert length_deviation("one", "one two") == -1
    assert numerical_fact_preservation("There were 20.", "There were 20 and 30.") == 0.5
    assert redundancy_ratio("Same words. Same words.") == 0.5
    assert repetition_rate("a a b") > 0
    assert 0 <= coherence_proxy("A fact here. A fact here.") <= 1


def test_bootstrap_significance_and_holm():
    bootstrap = paired_bootstrap([0.1, 0.2, -0.1, 0.3], resamples=1000, seed=13)
    permutation = paired_permutation([0.1, 0.2, -0.1, 0.3], resamples=1000, seed=13)
    effect = cohens_dz([0.1, 0.2, -0.1, 0.3])

    assert bootstrap["ci95_low"] <= bootstrap["ci95_high"]
    assert 0 <= permutation["p_value"] <= 1
    assert effect["n"] == 4
    assert holm_bonferroni([0.01, 0.04, 0.2]) == sorted(holm_bonferroni([0.01, 0.04, 0.2]))


def test_contamination_reports_exact_overlap(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    record = {
        "example_id": "x",
        "documents": [{"text": "Same source"}],
        "reference_summary": "Reference",
    }
    train.write_text(json.dumps(record) + "\n", encoding="utf-8")
    validation.write_text(json.dumps({"example_id": "y", "documents": [{"text": "Other"}]}) + "\n", encoding="utf-8")
    test.write_text(json.dumps(record) + "\n", encoding="utf-8")

    result = contamination(train, validation, test)

    assert result["train_test_overlap"] == 3
    assert result["contamination_detected"] is True


def test_contamination_detects_cluster_id_overlap(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    train.write_text(json.dumps({
        "example_id": "train-x",
        "cluster_id": "event-1",
        "documents": [{"text": "Train source"}],
    }) + "\n", encoding="utf-8")
    validation.write_text("{}", encoding="utf-8")
    test.write_text(json.dumps({
        "example_id": "test-x",
        "cluster_id": "event-1",
        "documents": [{"text": "Test source"}],
    }) + "\n", encoding="utf-8")

    result = contamination(train, validation, test)

    assert result["train_test_overlap"] == 1
    assert result["train_test_cluster_overlap"] == 1
    assert result["contamination_detected"] is True


def test_contamination_normalizes_text_and_ignores_empty_keys(tmp_path):
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    test = tmp_path / "test.jsonl"
    train.write_text(
        json.dumps({"example_id": None, "documents": [{"text": "Ａ <b>Story</b>\n now"}]})
        + "\n"
        + json.dumps({"example_id": "", "documents": [{"text": ""}]})
        + "\n",
        encoding="utf-8",
    )
    validation.write_text("{}\n", encoding="utf-8")
    test.write_text(
        json.dumps({"example_id": "different", "documents": [{"text": "a story now"}]})
        + "\n"
        + json.dumps({"documents": [{"text": ""}]})
        + "\n",
        encoding="utf-8",
    )

    result = contamination(train, validation, test)

    assert result["train_test_overlap"] == 2
    assert result["validation_test_overlap"] == 0
    assert result["train_validation_overlap"] == 0
