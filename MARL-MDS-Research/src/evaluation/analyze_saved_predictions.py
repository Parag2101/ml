"""Compute integrity-gated metrics and paired statistics from saved JSONL predictions."""
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.contamination import contamination
from evaluation.inference import stream_jsonl, validate_newsumm_test_gate
from evaluation.metrics.compression_ratio import compression_ratio
from evaluation.metrics.coverage_metrics import (
    entity_coverage,
    key_fact_coverage,
    numerical_fact_preservation,
    source_diversity,
)
from evaluation.metrics.redundancy import redundancy_ratio
from evaluation.metrics.rouge_metrics import rouge_score
from evaluation.statistical.bootstrap import paired_bootstrap
from evaluation.statistical.significance import (
    holm_bonferroni,
    paired_permutation,
)
from training.environment_info import training_environment


METRIC_VERSIONS = {
    "rouge": "repository-custom-implementation-v1",
    "lexical_coverage": "normalized-regex-term-overlap-v1",
    "redundancy": "exact-repeated-sentence-ratio-v1",
    "compression": "regex-word-count-ratio-v1",
    "diversity": "distinct-2-over-bigrams-v1",
    "efficiency": "prediction-jsonl-latency-v1",
}


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _distinct_2(text: str) -> float:
    tokens = re.findall(r"\w+", text.casefold())
    bigrams = list(zip(tokens, tokens[1:]))
    return len(set(bigrams)) / len(bigrams) if bigrams else 0.0


def _read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    if path.suffix.casefold() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            parsed_rows = [
                (line_number, dict(row))
                for line_number, row in enumerate(rows, 2)
            ]
    else:
        parsed_rows = enumerate(stream_jsonl(path), 1)
    for line_number, row in parsed_rows:
        if row.get("status", "ok") != "ok":
            raise ValueError(f"{path}:{line_number}: prediction status is not ok.")
        if isinstance(row.get("latency_seconds"), str):
            try:
                row["latency_seconds"] = float(row["latency_seconds"])
            except ValueError:
                row["latency_seconds"] = None
        example_id = row.get("example_id")
        prediction = row.get("prediction")
        if not isinstance(example_id, str) or not example_id:
            raise ValueError(f"{path}:{line_number}: missing non-empty example_id.")
        if not isinstance(prediction, str) or not prediction.strip():
            raise ValueError(f"{path}:{line_number}: missing non-empty prediction.")
        if example_id in predictions:
            raise ValueError(f"{path}:{line_number}: duplicate example_id {example_id!r}.")
        predictions[example_id] = row
    return predictions


def _metric_version_metadata() -> dict[str, Any]:
    try:
        version = importlib.metadata.version("bert-score")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return {
        **METRIC_VERSIONS,
        "bertscore": {
            "package_version": version,
            "status": "Not Run",
            "reason": "BERTScore requires explicit encoder/model evaluation.",
        },
        "nli_factuality": {
            "status": "N/A",
            "reason": "No NLI evaluator is installed and validated for this run.",
        },
    }


def analyze(
    prediction_paths: list[Path],
    *,
    train_path: Path,
    validation_path: Path,
    test_path: Path,
    manifest_path: Path,
    output_path: Path,
    resamples: int = 1000,
    seed: int = 13,
    model_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    if not prediction_paths:
        raise ValueError("Provide at least one saved prediction JSONL.")
    if resamples < 100:
        raise ValueError("resamples must be at least 100.")

    runtime = training_environment()
    gate = validate_newsumm_test_gate(test_path, manifest_path)
    split_overlap = contamination(train_path, validation_path, test_path)
    eligible = gate["status"] == "eligible" and not split_overlap["contamination_detected"]
    gold_by_id = {
        row["example_id"]: row
        for row in stream_jsonl(test_path)
        if isinstance(row.get("example_id"), str)
    }
    if len(gold_by_id) != gate.get("test_examples"):
        raise ValueError("Test rows require unique non-empty example_id values.")

    models: dict[str, dict[str, Any]] = {}
    aligned_scores: dict[str, dict[str, float]] = {}
    full_test_prediction_ids = set(gold_by_id)
    test_set_is_comparable = len(full_test_prediction_ids) > 1
    for path in prediction_paths:
        rows = _read_predictions(path)
        model_names = {str(row.get("model", path.stem)) for row in rows.values()}
        if len(model_names) > 1:
            raise ValueError(f"{path}: contains multiple model names.")
        model_name = (model_labels or {}).get(
            str(path), next(iter(model_names), path.stem)
        )
        if model_name in models:
            raise ValueError(f"Duplicate prediction model name: {model_name}.")
        unknown_ids = sorted(set(rows) - set(gold_by_id))
        if unknown_ids:
            raise ValueError(f"{path}: prediction IDs are absent from test split: {unknown_ids[:5]}")

        per_example = {}
        for example_id, prediction_row in rows.items():
            gold = gold_by_id[example_id]
            reference = gold.get("reference_summary")
            documents = gold.get("documents")
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"Test example {example_id!r} has no reference summary.")
            if not isinstance(documents, list):
                raise ValueError(f"Test example {example_id!r} has invalid documents.")
            if prediction_row.get("reference") not in (None, reference):
                raise ValueError(
                    f"{path}: saved reference does not match test row {example_id!r}."
                )
            summary = prediction_row["prediction"]
            source_documents = [
                str(document.get("text", ""))
                for document in documents
                if isinstance(document, dict)
            ]
            source_text = "\n".join(source_documents)
            rouge = rouge_score(summary, reference)
            per_example[example_id] = {
                **rouge,
                "source_entity_coverage": entity_coverage(summary, source_text),
                "reference_key_fact_coverage_proxy": key_fact_coverage(summary, reference),
                "source_numeric_preservation_proxy": numerical_fact_preservation(
                    summary, source_text
                ),
                "source_document_coverage_proxy": source_diversity(
                    source_documents, summary
                ),
                "redundancy_proxy": redundancy_ratio(summary),
                "compression_ratio": compression_ratio(source_text, summary),
                "distinct_2": _distinct_2(summary),
                "documents": len(source_documents),
            }

        latency = [
            float(row["latency_seconds"])
            for row in rows.values()
            if isinstance(row.get("latency_seconds"), (int, float))
            and row["latency_seconds"] > 0
        ]
        covers_full_test = set(rows) == full_test_prediction_ids
        model_status = (
            "measured"
            if eligible and covers_full_test and test_set_is_comparable else
            "pilot-only" if eligible and rows else
            "Not Run"
        )
        if eligible and rows:
            metric_names = [name for name in next(iter(per_example.values()))
                            if name != "documents"]
            metrics: dict[str, Any] = {
                name: _mean([example[name] for example in per_example.values()])
                for name in metric_names
            }
            metrics.update({
                "bertscore": {
                    "status": "Not Run",
                    "precision": None,
                    "recall": None,
                    "f1": None,
                },
                "unsupported_claim_rate": {"status": "N/A", "value": None},
                "contradiction_rate": {"status": "N/A", "value": None},
                "nli_factuality": {"status": "N/A", "value": None},
            })
        else:
            metrics = {
                name: {"status": "Not Run", "value": None}
                for name in (
                    "rouge1_f1", "rouge2_f1", "rougeL_f1", "rougeLsum_f1",
                    "source_entity_coverage", "reference_key_fact_coverage_proxy",
                    "source_numeric_preservation_proxy",
                    "source_document_coverage_proxy", "redundancy_proxy",
                    "compression_ratio", "distinct_2",
                )
            }
            metrics.update({
                "bertscore": {
                    "status": "Not Run",
                    "precision": None,
                    "recall": None,
                    "f1": None,
                },
                "unsupported_claim_rate": {"status": "N/A", "value": None},
                "contradiction_rate": {"status": "N/A", "value": None},
                "nli_factuality": {"status": "N/A", "value": None},
            })
        models[model_name] = {
            "prediction_file": str(path),
            "status": model_status,
            "evaluation_scope": (
                "full_test" if model_status == "measured" else
                "pilot-only" if model_status == "pilot-only" else
                "Not Run"
            ),
            "covers_full_test_split": covers_full_test,
            "examples": len(rows),
            "metrics": metrics,
            "efficiency": {
                "latency_seconds_mean": _mean(latency) if eligible else None,
                "throughput_examples_per_second": (
                    len(latency) / sum(latency) if eligible and latency else None
                ),
                "latency_status": (
                    "measured" if eligible and latency and model_status == "measured"
                    else "pilot-only" if eligible and latency else "Not Run"
                ),
                "parameter_count": None,
                "parameter_count_status": "Not Run",
                "peak_gpu_vram_bytes": None,
                "peak_gpu_vram_status": "N/A",
                "gpu_hours": None,
                "gpu_hours_status": "N/A",
            },
            "robustness_slices": {
                "status": (
                    "measured" if model_status == "measured" else
                    "pilot-only" if model_status == "pilot-only" else
                    "Not Run"
                ),
                "by_source_document_count": (
                    {
                        str(count): {
                            "examples": sum(
                                value["documents"] == count
                                for value in per_example.values()
                            ),
                            "rouge1_f1": _mean([
                                value["rouge1_f1"]
                                for value in per_example.values()
                                if value["documents"] == count
                            ]),
                        }
                        for count in sorted({
                            value["documents"] for value in per_example.values()
                        })
                    } if eligible else None
                ),
            },
        }
        aligned_scores[model_name] = {
            example_id: value["rouge1_f1"]
            for example_id, value in per_example.items()
        }

    comparisons = []
    comparison_p_values = []
    model_names = sorted(models)
    all_models_cover_test = all(
        models[name]["covers_full_test_split"] for name in model_names
    )
    if eligible and len(model_names) > 1 and all_models_cover_test and test_set_is_comparable:
        reference_model = model_names[0]
        for model_name in model_names[1:]:
            common_ids = sorted(
                set(aligned_scores[reference_model]) & set(aligned_scores[model_name])
            )
            if not common_ids:
                comparisons.append({
                    "reference_model": reference_model,
                    "model": model_name,
                    "status": "Not Run",
                    "reason": "No aligned prediction IDs.",
                })
                continue
            differences = [
                aligned_scores[model_name][example_id]
                - aligned_scores[reference_model][example_id]
                for example_id in common_ids
            ]
            bootstrap = paired_bootstrap(differences, resamples=resamples, seed=seed)
            permutation = paired_permutation(
                differences, resamples=resamples, seed=seed
            )
            comparison_p_values.append(permutation["p_value"])
            comparisons.append({
                "reference_model": reference_model,
                "model": model_name,
                "status": "measured",
                "metric": "ROUGE-1 F1",
                "n_paired": len(common_ids),
                "paired_bootstrap_95ci": bootstrap,
                "paired_permutation": permutation,
            })
        corrected = holm_bonferroni(comparison_p_values)
        for comparison, corrected_p in zip(
            [item for item in comparisons if item["status"] == "measured"],
            corrected,
        ):
            comparison["holm_adjusted_p_value"] = corrected_p
    else:
        comparisons = [{
            "status": "Not Run",
            "reason": (
                "The provenance/split gate blocks statistical evaluation."
                if not eligible else
                "Full identical test-split predictions from every model are required for paired inference."
                if len(model_names) > 1 and (not all_models_cover_test or not test_set_is_comparable) else
                "At least two model prediction files are required."
            ),
        }]

    any_predictions = any(model["examples"] for model in models.values())
    any_full_test_model = any(
        model["status"] == "measured" for model in models.values()
    )
    report = {
        "status": (
            "measured" if eligible and any_full_test_model else
            "pilot-only" if eligible and any_predictions else
            "Not Run"
        ),
        "evaluation_scope": (
            "full_test" if eligible and any_full_test_model else
            "pilot-only" if eligible and any_predictions else
            "Not Run"
        ),
        "dataset_gate": gate,
        "contamination": split_overlap,
        "comparison_gate": "eligible" if eligible else "blocked",
        "execution_environment": runtime,
        "metric_execution": {
            "device": "CPU",
            "implementation": "repository-native Python metric functions",
            "inference_device": runtime["device"],
            "inference_execution_mode": runtime["execution_mode"],
        },
        "models": models,
        "paired_comparisons": comparisons,
        "metric_versions": _metric_version_metadata(),
        "human_evaluation": {
            "status": "Not Run",
            "agreement_status": "Not Run",
            "template": "src/evaluation/human_evaluation/annotation_protocol.md",
        },
        "limitations": [
            "Lexical coverage and document-coverage values are proxies, not factuality judgments.",
            "NLI unsupported/contradiction metrics are N/A without a validated evaluator.",
            "No metrics are calculated when source provenance or split gates fail.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--train", type=Path, default=Path("data/multinews/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/multinews/validation.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/multinews/test.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/multinews/dataset_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("reports/multinews/saved_prediction_metrics.json"))
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    report = analyze(
        args.predictions,
        train_path=args.train,
        validation_path=args.validation,
        test_path=args.test,
        manifest_path=args.manifest,
        output_path=args.output,
        resamples=args.resamples,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "measured" else 2


if __name__ == "__main__":
    raise SystemExit(main())
