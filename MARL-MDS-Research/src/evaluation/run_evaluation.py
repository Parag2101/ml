"""Start or reproduce the benchmark gate and emit only measured/blocked artifacts."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.inference import validate_newsumm_test_gate
from evaluation.model_loader import MODEL_SPECS, runtime_diagnostics, validate_checkpoint
from evaluation.contamination import contamination
from evaluation.reproducibility import write_manifest


ABLATIONS = (
    ("complete", "Complete MARL-MDS"),
    ("no_a1", "Without Hamilton Packing"),
    ("no_a2", "Without Cross-Document Aggregation"),
    ("no_a3", "Without Faithful Generator"),
    ("no_rl", "Without RL"),
    ("no_factuality_reward", "Without factuality reward"),
    ("no_coverage_reward", "Without coverage reward"),
    ("no_redundancy_penalty", "Without redundancy penalty"),
    ("no_kl", "Without KL regularization"),
    ("independent_agents", "Independent rather than cooperative agents"),
)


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


def write_model_configs(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "model", "architecture", "checkpoint", "task_adaptation",
            "context_limit", "fine_tuning_required", "checkpoint_status",
            "loads", "parameter_count",
        ])
        writer.writeheader()
        for spec in MODEL_SPECS.values():
            validation = validate_checkpoint(spec)
            writer.writerow({
                "model": spec.model_id,
                "architecture": spec.architecture,
                "checkpoint": spec.checkpoint,
                "task_adaptation": spec.task_adaptation,
                "context_limit": spec.context_limit,
                "fine_tuning_required": spec.fine_tuning_required,
                "checkpoint_status": validation["status"],
                "loads": validation["loads"],
                "parameter_count": validation["parameter_count"],
            })


def write_blocked_report(output_dir: Path, gate: dict[str, Any],
                         dataset: dict[str, Any],
                         contamination_report: dict[str, Any]) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime = runtime_diagnostics()
    report = {
        "status": "blocked",
        "benchmark_executed": False,
        "results_measured": False,
        "gate": gate,
        "newsumm_characteristics": dataset,
        "contamination": contamination_report,
        "supported_datasets": [
            {"dataset": str(gate["dataset"]), "status": gate["status"], "reason": gate["reason"]},
            {"dataset": "CNN/DailyMail", "status": "not_accessed", "reason": "No official split or license evidence in this workspace."},
            {"dataset": "Newsroom", "status": "not_accessed", "reason": "No official split or license evidence in this workspace."},
            {"dataset": "Multi-News", "status": "not_accessed", "reason": "No dataset or verified local split in this workspace."},
        ],
        "runtime": runtime,
        "model_status": [
            validate_checkpoint(spec) for spec in MODEL_SPECS.values()
        ],
        "ablation_status": [
            {"configuration": label, "status": "blocked",
             "reason": "No trained MARL-MDS checkpoint or measured reward components."}
            for _, label in ABLATIONS
        ],
        "training_and_evaluation_warning": (
            "No aggregate or sample result was invented. "
            "Structural MDS eligibility does not replace the missing trained checkpoints "
            "and measured baseline results."
        ),
    }
    (output_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    lines = [
        "# Benchmark evaluation report",
        "",
        "**Status:** blocked",
        "",
        "## Execution decision",
        "",
        "No baseline or MARL-MDS benchmark run was started because:",
        "",
        "- The original NewsSumm release has zero verified event-level clusters.",
        "- No production dataset-backed SFT/RL model checkpoint exists.",
        f"- Verified MDS gate: `{gate['status']}`.",
        f"- Torch: `{runtime['torch_installed']}`; Transformers: `{runtime['transformers_installed']}`.",
        f"- GPU: `{runtime['gpu_model'] or 'not available or not detected'}`.",
        "- CNN/DailyMail and Newsroom are not present with verified local splits.",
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
        "All prediction, metric, table, chart, ablation, and significance values remain "
        "unmeasured. No fabricated baseline checkpoints or experimental scores are reported.",
        "",
    ]
    (output_dir / "benchmark_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--newsumm-test", type=Path, default=Path("data/splits/test.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("data/splits/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/splits/validation.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/splits/dataset_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--tables-dir", type=Path, default=Path("outputs/tables"))
    args = parser.parse_args()
    gate = validate_newsumm_test_gate(args.newsumm_test, args.manifest)
    dataset = dataset_characteristics(args.newsumm_test)
    write_model_configs(args.tables_dir / "model_configurations.csv")
    contamination_report = contamination(
        args.train,
        args.validation,
        args.newsumm_test,
    )
    write_manifest(args.output_dir / "reproducibility_report.json")
    report = write_blocked_report(
        args.output_dir, gate, dataset, contamination_report
    )
    print(json.dumps(report, indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
