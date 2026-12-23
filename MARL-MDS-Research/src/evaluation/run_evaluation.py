"""Run the evaluation gate and emit measured, pilot-only, or Not Run artifacts."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.inference import stream_jsonl, validate_newsumm_test_gate
from evaluation.metrics.rouge_metrics import rouge_rows
from evaluation.metrics.factuality_metrics import factuality_status
from evaluation.model_loader import (
    MODEL_SPECS,
    load_checkpoint,
    runtime_diagnostics,
    validate_checkpoint,
)
from evaluation.contamination import contamination
from evaluation.reproducibility import write_manifest


ABLATIONS = (
    ("A0", "Complete MARL-MDS"),
    ("A1", "SFT-only / no RL"),
    ("A2", "Without Hamilton Packing"),
    ("A3", "Without Cross-Document Aggregation"),
    ("A4", "Without generator RL"),
    ("A5", "Without factuality reward"),
    ("A6", "Without coverage reward"),
    ("A7", "Without redundancy penalty"),
)


def evaluate_local_baseline(spec, test_path: Path, output_dir: Path,
                            limit: int) -> dict[str, Any]:
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        spec.checkpoint,
        revision=spec.hub_revision,
        local_files_only=True,
    )
    model = load_checkpoint(
        spec.checkpoint,
        device="cpu",
        local_files_only=True,
        revision=spec.hub_revision,
    )
    model.eval()
    prediction_path = output_dir / "predictions" / f"{spec.model_id.lower().replace('-', '_')}.jsonl"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    pairs = []
    attempted = failed = truncated_count = 0
    elapsed = 0.0
    with prediction_path.open("w", encoding="utf-8") as target:
        for row in stream_jsonl(test_path):
            if attempted >= limit:
                break
            attempted += 1
            source = "\n\n".join(
                str(document.get("text", ""))
                for document in row.get("documents", [])
            )
            input_length = len(
                tokenizer(source, truncation=False)["input_ids"]
            )
            truncated = bool(spec.context_limit and input_length > spec.context_limit)
            truncated_count += int(truncated)
            encoded = tokenizer(
                source,
                return_tensors="pt",
                truncation=True,
                max_length=spec.context_limit,
            )
            started = time.perf_counter()
            try:
                with torch.inference_mode():
                    generated = model.generate(
                        **encoded,
                        max_new_tokens=160,
                        num_beams=4,
                        do_sample=False,
                    )
                prediction = tokenizer.decode(
                    generated[0], skip_special_tokens=True
                ).strip()
                if not prediction:
                    raise ValueError("Model produced an empty summary.")
            except (RuntimeError, ValueError, TypeError) as exc:
                failed += 1
                target.write(json.dumps({
                    "status": "failed",
                    "model": spec.model_id,
                    "example_id": row.get("example_id"),
                    "error": type(exc).__name__,
                    "message": str(exc),
                    "truncated": truncated,
                }, ensure_ascii=False) + "\n")
                continue
            latency = time.perf_counter() - started
            elapsed += latency
            reference = str(row["reference_summary"])
            pairs.append((prediction, reference))
            target.write(json.dumps({
                "status": "ok",
                "model": spec.model_id,
                "checkpoint": spec.checkpoint,
                "revision": spec.hub_revision,
                "example_id": row["example_id"],
                "prediction": prediction,
                "reference": reference,
                "input_tokens_before_truncation": input_length,
                "truncated": truncated,
                "latency_seconds": latency,
            }, ensure_ascii=False) + "\n")
    del model
    return {
        "model": spec.model_id,
        "checkpoint": spec.checkpoint,
        "revision": spec.hub_revision,
        "status": "pilot-only" if pairs else "failed",
        "attempted": attempted,
        "processed": len(pairs),
        "failed": failed,
        "input_truncated_examples": truncated_count,
        "mean_latency_seconds": elapsed / max(len(pairs), 1),
        "metrics": rouge_rows(pairs) if pairs else None,
        "predictions": str(prediction_path),
        "reason": None if pairs else "No predictions were successfully generated.",
    }


def dataset_characteristics(test_path: Path) -> dict[str, Any]:
    examples = 0
    source_words = 0
    reference_words = 0
    documents = []
    import re
    import json
    with test_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            examples += 1
            docs = row.get("documents") or []
            documents.append(len(docs))
            source_words += sum(len(re.findall(r"\w+", str(doc.get("text", "")))) for doc in docs)
            reference_words += len(re.findall(r"\w+", str(row.get("reference_summary", ""))))
    return {
        "test_examples": examples,
        "average_documents": sum(documents) / max(examples, 1),
        "average_source_length_words": source_words / max(examples, 1),
        "average_reference_length_words": reference_words / max(examples, 1),
        "mds_or_sds": "MDS",
    }


def write_model_configs(path: Path, model_status: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "model", "architecture", "checkpoint", "hub_revision", "provenance",
            "task_adaptation",
            "context_limit", "fine_tuning_required", "checkpoint_status",
            "loads", "parameter_count",
        ])
        writer.writeheader()
        for spec, validation in zip(MODEL_SPECS.values(), model_status):
            writer.writerow({
                "model": spec.model_id,
                "architecture": spec.architecture,
                "checkpoint": spec.checkpoint,
                "hub_revision": spec.hub_revision,
                "provenance": validation["provenance"],
                "task_adaptation": spec.task_adaptation,
                "context_limit": spec.context_limit,
                "fine_tuning_required": spec.fine_tuning_required,
                "checkpoint_status": validation["status"],
                "loads": validation["loads"],
                "parameter_count": validation["parameter_count"],
            })


def write_blocked_report(output_dir: Path, gate: dict[str, Any],
                         dataset: dict[str, Any],
                         contamination_report: dict[str, Any],
                         model_status: list[dict[str, Any]],
                         evaluation_results: list[dict[str, Any]] | None = None
                         ) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = runtime_diagnostics()
    measured = evaluation_results or []
    results_measured = any(item["processed"] > 0 for item in measured)
    checkpoint_probes = [
        item for item in model_status if item["model"] != "MARL-MDS"
    ]
    checkpoint_probe_status = (
        "Not Run"
        if all(item["status"] == "Not Run" for item in checkpoint_probes)
        else "completed"
    )
    pilot_prediction = output_dir / "predictions" / "bart.jsonl"
    report_status = "pilot-only" if results_measured else "Not Run"
    report = {
        "status": report_status,
        "gate_status": gate["status"],
        "experiment_executed": results_measured,
        "benchmark_executed": False,
        "results_measured": results_measured,
        "evaluation_scope": "pilot-only" if measured else "Not Run",
        "full_test_evaluation": False,
        "dataset_scope": {
            "active_checkout_dataset": "Multi-News",
            "active_checkout_scope_flag": (
                "active_checkout_prepared_multinews_not_upstream_verified"
            ),
            "roadmap_primary_dataset": "NewsSumm",
            "roadmap_primary_scope_flag": "roadmap_primary_native_mds_candidate",
        },
        "gate": gate,
        "dataset_characteristics": dataset,
        "contamination": contamination_report,
        "supported_datasets": [
            {"dataset": str(gate["dataset"]), "status": gate["status"], "reason": gate["reason"]},
            {"dataset": "CNN/DailyMail", "status": "Not Run", "scope": "single-document only", "reason": "No official split or license evidence in this workspace."},
            {"dataset": "Newsroom", "status": "Not Run", "scope": "single-document only", "reason": "No official split or license evidence in this workspace."},
        ],
        "runtime": runtime,
        "model_status": model_status,
        "checkpoint_probe_status": checkpoint_probe_status,
        "metric_status": {
            "rouge": {
                "status": "pilot-only" if results_measured else "Not Run",
                "implementation": "src/evaluation/metrics/rouge_metrics.py",
                "version": "repository implementation; tokenizer/version not externally pinned",
            },
            "bertscore": {
                "package_installed": importlib.util.find_spec("bert_score") is not None,
                "status": "Not Run",
                "reason": "BERTScore encoder inference was not part of this bounded run.",
            },
            "factuality": factuality_status(),
            "unsupported_claim_rate": factuality_status()["unsupported_claim_rate"],
            "contradiction_rate": factuality_status()["contradiction_rate"],
            "coverage": {"status": "Not Run", "value": None},
            "redundancy": {"status": "Not Run", "value": None},
            "diversity": {"status": "Not Run", "value": None},
            "compression": {"status": "Not Run", "value": None},
            "latency_throughput_peak_vram": {
                "status": "pilot-only" if results_measured else "Not Run",
                "reason": "No comparable benchmark batch was executed.",
            },
            "paired_bootstrap_ci": {"status": "Not Run"},
            "multiple_comparison_correction": {"status": "Not Run"},
            "robustness_slices": {"status": "Not Run"},
            "human_evaluation": {"status": "Not Run"},
        },
        "baseline_results": measured,
        "pilot_artifacts": (
            [{
                "model": "BART",
                "prediction_file": str(pilot_prediction),
                "status": "pilot-only",
                "included_in_comparison": False,
                "reason": (
                    "A one-example smoke artifact is not a benchmark and does not "
                    "pass the current source-provenance gate."
                ),
            }]
            if pilot_prediction.is_file() else []
        ),
        "baseline_skip_reasons": [
            {
                "model": item["model"],
                "reason": item.get("reason"),
            }
            for item in measured if item["status"] in {"failed", "Not Run"}
        ],
        "ablation_status": [
            {"id": ablation_id, "configuration": label, "status": "Not Run",
             "reason": "No controlled ablation checkpoint/run manifest verifies this configuration."}
            for ablation_id, label in ABLATIONS
        ],
        "training_and_evaluation_warning": (
            "No aggregate or sample result was invented. "
            "The prepared splits' structural checks do not establish upstream "
            "provenance, license, event-cluster semantics, or cluster-gold linkage. "
            "Each checkpoint must pass preflight and predictions must be measured."
        ),
    }
    (output_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Benchmark evaluation report",
        "",
        f"**Status:** {report_status}",
        "",
        "## Execution decision",
        "",
        (
            "A bounded one-example pilot ran; this is not a benchmark or full-test result."
            if results_measured else
            "No benchmark predictions were measured because:"
        ),
        "",
        "- MARL-MDS has no trained checkpoint.",
        f"- Verified MDS gate: `{gate['status']}` ({gate['dataset']}).",
        (
            "- Baseline checkpoint probes: `Not Run`."
            if checkpoint_probe_status == "Not Run" else
            f"- Locally loadable baseline checkpoints: "
            f"{sum(bool(item['loads']) for item in model_status)}/{len(model_status) - 1}."
        ),
        f"- Torch: `{runtime['torch_installed']}`; Transformers: `{runtime['transformers_installed']}`.",
        f"- Execution device: `{runtime['device']}`; GPU: "
        f"`{runtime['gpu_model'] or 'unavailable'}`.",
        f"- Contamination detected: `{contamination_report['contamination_detected']}`.",
        "",
        "## Baseline output status",
        "",
        "| Model | Status | N | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Truncated inputs |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for item in measured:
        metrics = item.get("metrics") or {}
        lines.append(
            f"| {item['model']} | {item['status']} | {item['processed']} | "
            f"{metrics.get('rouge1_f1', '')} | {metrics.get('rouge2_f1', '')} | "
            f"{metrics.get('rougeL_f1', '')} | {item.get('input_truncated_examples', '')} |"
        )
    lines.extend([
        "",
        "Unavailable checkpoints and failed models retain explicit reasons in "
        "`benchmark_report.json`; MARL-MDS and ablations remain unmeasured.",
        "",
        "## Dataset characteristics",
        "",
        f"- Test examples: {dataset['test_examples']}",
        f"- Average documents per example: {dataset['average_documents']:.6f}",
        f"- Average source length: {dataset['average_source_length_words']:.6f}",
        f"- Average reference length: {dataset['average_reference_length_words']:.6f}",
        f"- Classification: {dataset['mds_or_sds']}",
        "",
        "## Split contamination",
        "",
        f"- Train/test overlap: {contamination_report['train_test_overlap']}",
        f"- Validation/test overlap: {contamination_report['validation_test_overlap']}",
        f"- Train/validation overlap: {contamination_report['train_validation_overlap']}",
        "- Counts are intersecting ID/text-hash keys, not necessarily unique example pairs.",
        f"- Contamination detected: {contamination_report['contamination_detected']}",
        "",
        "## Scientific integrity",
        "",
        (
            "The measured smoke metrics cover only the bounded examples and must not "
            "be presented as full test-set or thesis benchmark results."
            if results_measured else
            "All prediction, metric, table, chart, ablation, and significance values remain "
            "unmeasured. No fabricated baseline checkpoints or experimental scores are reported."
        ),
        "",
    ])
    (output_dir / "benchmark_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", "--newsumm-test", dest="test_path", type=Path,
                        default=Path("data/multinews/test.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/multinews/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/multinews/validation.jsonl"))
    parser.add_argument("--manifest", type=Path,
                        default=Path("data/multinews/dataset_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/multinews"))
    parser.add_argument("--tables-dir", type=Path, default=Path("outputs/tables"))
    parser.add_argument("--execute", action="store_true",
                        help="Run bounded local baseline inference; requires --limit.")
    parser.add_argument("--limit", type=int,
                        help="Maximum held-out examples per locally loadable baseline.")
    parser.add_argument(
        "--confirm-checkpoint-licenses",
        action="store_true",
        help="Confirm each selected checkpoint's license has been reviewed for this use.",
    )
    parser.add_argument(
        "--allow-cpu-smoke",
        action="store_true",
        help="Allow exactly one CPU-only pilot example; not a benchmark run.",
    )
    args = parser.parse_args()
    if args.execute and (args.limit is None or args.limit <= 0):
        parser.error("--execute requires a positive --limit.")
    if args.allow_cpu_smoke and args.limit != 1:
        parser.error("--allow-cpu-smoke is limited to exactly one example.")
    gate = validate_newsumm_test_gate(args.test_path, args.manifest)
    dataset = dataset_characteristics(args.test_path)
    contamination_report = contamination(
        args.train,
        args.validation,
        args.test_path,
    )
    execution_blockers = []
    runtime = runtime_diagnostics()
    if args.execute:
        if gate["status"] != "eligible":
            execution_blockers.append(
                f"Dataset provenance gate is {gate['status']}: {gate['reason']}"
            )
        if contamination_report["contamination_detected"]:
            execution_blockers.append("Exact cross-split contamination was detected.")
        if not args.confirm_checkpoint_licenses:
            execution_blockers.append(
                "Checkpoint license review was not explicitly confirmed."
            )
        if not runtime["cuda_available"] and not args.allow_cpu_smoke:
            execution_blockers.append(
                "CUDA is unavailable; CPU execution requires --allow-cpu-smoke "
                "and --limit 1."
            )
    probe_checkpoints = bool(args.execute and not execution_blockers)
    model_status = [
        validate_checkpoint(spec, probe=probe_checkpoints)
        for spec in MODEL_SPECS.values()
    ]
    write_model_configs(args.tables_dir / "model_configurations.csv", model_status)
    evaluation_results = []
    if args.execute:
        if execution_blockers:
            evaluation_results = [
                {
                    "model": spec.model_id,
                    "checkpoint": spec.checkpoint,
                    "revision": spec.hub_revision,
                    "status": "Not Run",
                    "processed": 0,
                    "attempted": 0,
                    "failed": 0,
                    "metrics": None,
                    "reason": "; ".join(execution_blockers),
                }
                for spec in MODEL_SPECS.values()
            ]
        else:
            status_by_model = {entry["model"]: entry for entry in model_status}
            for spec in MODEL_SPECS.values():
                checkpoint_status = status_by_model[spec.model_id]
                if not checkpoint_status["loads"]:
                    evaluation_results.append({
                        "model": spec.model_id,
                        "checkpoint": spec.checkpoint,
                        "revision": spec.hub_revision,
                        "status": "Not Run",
                        "processed": 0,
                        "attempted": 0,
                        "failed": 0,
                        "metrics": None,
                        "reason": checkpoint_status["reason"],
                    })
                    continue
                try:
                    evaluation_results.append(
                        evaluate_local_baseline(
                            spec, args.test_path, args.output_dir, args.limit
                        )
                    )
                except (ImportError, OSError, RuntimeError, ValueError) as exc:
                    evaluation_results.append({
                        "model": spec.model_id,
                        "checkpoint": spec.checkpoint,
                        "revision": spec.hub_revision,
                        "status": "failed",
                        "processed": 0,
                        "attempted": 0,
                        "failed": 0,
                        "metrics": None,
                        "reason": f"{type(exc).__name__}: {exc}",
                    })
        results_path = args.tables_dir / "baseline_results.csv"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with results_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "model", "checkpoint", "revision", "status", "attempted",
                "processed", "failed", "input_truncated_examples",
                "mean_latency_seconds", "rouge1_f1", "rouge2_f1",
                "rougeL_f1", "reason",
            ])
            writer.writeheader()
            for item in evaluation_results:
                metrics = item.get("metrics") or {}
                writer.writerow({
                    **{key: item.get(key) for key in (
                        "model", "checkpoint", "revision", "status",
                        "attempted", "processed", "failed",
                        "input_truncated_examples", "mean_latency_seconds", "reason",
                    )},
                    "rouge1_f1": metrics.get("rouge1_f1"),
                    "rouge2_f1": metrics.get("rouge2_f1"),
                    "rougeL_f1": metrics.get("rougeL_f1"),
                })
    write_manifest(
        args.output_dir / "reproducibility_report.json",
        dataset_manifest_path=args.manifest,
        test_path=args.test_path,
        experiment_executed=any(
            item.get("processed", 0) > 0 for item in evaluation_results
        ),
    )
    report = write_blocked_report(
        args.output_dir, gate, dataset, contamination_report, model_status,
        evaluation_results or None,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["results_measured"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
