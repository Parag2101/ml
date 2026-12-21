"""Common inference adapter and strict test-set gate."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

from training.provenance import inspect_dataset_provenance


class EvaluationGateError(RuntimeError):
    pass


def stream_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EvaluationGateError(
                    f"Invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise EvaluationGateError(
                    f"Expected a JSON object in {path} at line {line_number}."
                )
            yield record


def validate_newsumm_test_gate(test_path: Path, manifest_path: Path) -> dict[str, Any]:
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("strict_group_disjoint") is True:
        row_count = 0
        document_count = 0
        wrong_split = 0
        missing_references = 0
        for row in stream_jsonl(test_path):
            row_count += 1
            documents = row.get("documents")
            documents_count = len(documents) if isinstance(documents, list) else 0
            document_count += documents_count
            wrong_split += row.get("split") != "test"
            missing_references += (
                not isinstance(row.get("reference_summary"), str)
                or not row["reference_summary"].strip()
            )
            cluster_id = row.get("cluster_id")
            if (
                documents_count < 2
                or row.get("cluster_ground_truth") is not True
                or not isinstance(cluster_id, str)
                or not cluster_id.strip()
            ):
                return {
                    "status": "blocked",
                    "dataset": manifest.get("source", "verified MDS"),
                    "test_examples": row_count,
                    "documents_per_example": document_count / max(row_count, 1),
                    "wrong_split_rows": wrong_split,
                    "missing_reference_rows": missing_references,
                    "mds_evaluation_valid": False,
                    "reason": "Verified-MDS manifest was found, but a test row has fewer than two documents.",
                    "test_used_for_model_selection": False,
                }
        if not row_count or wrong_split or missing_references:
            return {
                "status": "blocked",
                "dataset": manifest.get("source", "verified MDS"),
                "test_examples": row_count,
                "documents_per_example": document_count / max(row_count, 1),
                "wrong_split_rows": wrong_split,
                "missing_reference_rows": missing_references,
                "mds_evaluation_valid": False,
                "reason": (
                    "Verified-MDS test split is empty, contains rows assigned to "
                    "another split, or has missing references."
                ),
                "test_used_for_model_selection": False,
            }
        provenance = inspect_dataset_provenance(manifest_path, require_clusters=True)
        if not provenance["verified"]:
            return {
                "status": "blocked",
                "dataset": manifest.get("source", "MDS dataset"),
                "test_examples": row_count,
                "documents_per_example": document_count / max(row_count, 1),
                "wrong_split_rows": wrong_split,
                "missing_reference_rows": missing_references,
                "mds_evaluation_valid": False,
                "source_provenance": provenance,
                "reason": (
                    "Structural checks passed, but source provenance, licensing, "
                    "event-cluster validity, or cluster-level gold linkage is "
                    "unverified."
                ),
                "test_used_for_model_selection": False,
            }
        return {
            "status": "eligible",
            "dataset": manifest.get("source", "verified MDS"),
            "test_examples": row_count,
            "documents_per_example": document_count / max(row_count, 1),
            "wrong_split_rows": wrong_split,
            "missing_reference_rows": missing_references,
            "mds_evaluation_valid": True,
            "reason": "Strict group-disjoint verified-MDS split passed structural validation.",
            "test_used_for_model_selection": False,
        }
    if manifest.get("cluster_ground_truth") is not False:
        raise EvaluationGateError(
            "Refuse to assume NewsSumm test clusters are verified."
        )
    if manifest.get("cluster_id") is not None:
        raise EvaluationGateError("Unexpected cluster field in NewsSumm fallback manifest.")
    row_count = 0
    document_count = 0
    wrong_split = 0
    missing_references = 0
    for row in stream_jsonl(test_path):
        row_count += 1
        documents = row.get("documents")
        document_count += len(documents) if isinstance(documents, list) else 0
        wrong_split += row.get("split") != "test"
        missing_references += (
            not isinstance(row.get("reference_summary"), str)
            or not row["reference_summary"].strip()
        )
    return {
        "status": "blocked",
        "dataset": "NewsSumm",
        "test_examples": row_count,
        "documents_per_example": document_count / max(row_count, 1),
        "wrong_split_rows": wrong_split,
        "missing_reference_rows": missing_references,
        "mds_evaluation_valid": False,
        "reason": "Published NewsSumm test rows are single-document fallback rows with no verified event clusters.",
        "test_used_for_model_selection": False,
    }


class InferenceRecorder:
    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def run(self, model_name: str, dataset: str, examples: Iterator[Mapping[str, Any]],
            predictor: Any, limit: int | None = None) -> dict[str, Any]:
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive when provided.")
        processed = 0
        attempted = 0
        known_truncation = 0
        truncated_count = 0
        failures = []
        started = time.perf_counter()
        with self.output_path.open("w", encoding="utf-8") as target:
            for index, example in enumerate(examples):
                if limit is not None and attempted >= limit:
                    break
                attempted += 1
                try:
                    step_start = time.perf_counter()
                    prediction = predictor(example)
                    elapsed = time.perf_counter() - step_start
                    if isinstance(prediction, Mapping):
                        summary = prediction.get("prediction")
                        truncated = prediction.get("truncated")
                        truncation_reason = prediction.get("truncation_reason")
                    else:
                        summary = prediction
                        truncated = None
                        truncation_reason = None
                    if not isinstance(summary, str) or not summary.strip():
                        raise ValueError("Predictor must return a non-empty summary string.")
                    if isinstance(truncated, bool):
                        known_truncation += 1
                        truncated_count += int(truncated)
                    record = {
                        "status": "ok",
                        "model": model_name,
                        "dataset": dataset,
                        "example_id": example.get("example_id"),
                        "reference": example.get("reference_summary"),
                        "prediction": summary,
                        "source_document_count": len(example.get("documents", [])),
                        "truncated": truncated,
                        "truncation_reason": truncation_reason,
                        "latency_seconds": elapsed,
                    }
                    target.write(json.dumps(record, ensure_ascii=False) + "\n")
                    processed += 1
                except Exception as exc:
                    failure = {
                        "index": index,
                        "example_id": example.get("example_id"),
                        "error": type(exc).__name__,
                        "message": str(exc),
                    }
                    failures.append(failure)
                    target.write(json.dumps({
                        "status": "failed",
                        "model": model_name,
                        "dataset": dataset,
                        **failure,
                        "prediction": None,
                        "truncated": None,
                    }, ensure_ascii=False) + "\n")
        elapsed = time.perf_counter() - started
        return {
            "model": model_name,
            "dataset": dataset,
            "processed": processed,
            "attempted": attempted,
            "failed": len(failures),
            "missing_predictions": len(failures),
            "failures": failures,
            "truncation_rate": (
                truncated_count / known_truncation if known_truncation else None
            ),
            "truncation_known_predictions": known_truncation,
            "truncation_unknown_predictions": attempted - known_truncation,
            "wall_seconds": elapsed,
            "predictions": str(self.output_path),
        }
