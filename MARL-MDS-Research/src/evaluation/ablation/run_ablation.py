"""Gate ablations until controlled trained configurations exist."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.analyze_saved_predictions import analyze


CONFIGURATIONS = (
    ("A0", "complete_marl_mds"),
    ("A1", "sft_only_no_rl"),
    ("A2", "without_hamilton_packing"),
    ("A3", "without_cross_document_aggregation"),
    ("A4", "without_generator_rl"),
    ("A5", "without_factuality_reward"),
    ("A6", "without_coverage_reward"),
    ("A7", "without_redundancy_penalty"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/ablation_report.json"))
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/multinews/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/multinews/validation.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/multinews/test.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("data/multinews/dataset_manifest.json"))
    args = parser.parse_args()
    existing_predictions = []
    missing_predictions = []
    if args.predictions_dir:
        for ablation_id, _ in CONFIGURATIONS:
            candidates = [
                args.predictions_dir / f"{ablation_id}.jsonl",
                args.predictions_dir / f"{ablation_id}.csv",
            ]
            match = next((path for path in candidates if path.is_file()), None)
            if match:
                existing_predictions.append(match)
            else:
                missing_predictions.append(ablation_id)

    report = {
        "status": "blocked",
        "experiment_executed": False,
        "reason": (
            "Source provenance and cluster-level gold linkage are unverified; "
            "no integrated MARL checkpoint or saved predictions exist."
        ),
        "configurations": [
            {
                "id": ablation_id,
                "name": name,
                "status": "Not Run",
                "prediction_status": "provided" if (
                    args.predictions_dir and ablation_id not in missing_predictions
                ) else "Not Run",
                "reason": (
                    "Prediction file found; metrics are computed only if the shared "
                    "source-provenance and split-contamination gates pass."
                    if args.predictions_dir and ablation_id not in missing_predictions
                    else "No saved prediction file or controlled retraining artifact."
                ),
            }
            for ablation_id, name in CONFIGURATIONS
        ],
        "sensitivity_sweeps": {
            "status": "Not Run",
            "reason": (
                "No registered hyperparameter/value manifest or controlled "
                "prediction grid was supplied."
            ),
        },
    }
    if existing_predictions:
        analysis_path = args.output.with_name(args.output.stem + "_prediction_analysis.json")
        prediction_analysis = analyze(
            existing_predictions,
            train_path=args.train,
            validation_path=args.validation,
            test_path=args.test,
            manifest_path=args.manifest,
            output_path=analysis_path,
            model_labels={str(path): path.stem for path in existing_predictions},
        )
        report["prediction_analysis"] = str(analysis_path)
        report["source_provenance_gate"] = prediction_analysis["dataset_gate"]
        report["comparison_gate"] = prediction_analysis["comparison_gate"]
        for entry in report["configurations"]:
            if entry["id"] in missing_predictions:
                continue
            model_name = (
                entry["id"]
                if entry["id"] in prediction_analysis["models"] else None
            )
            entry["status"] = (
                prediction_analysis["models"][model_name]["status"]
                if model_name else "Not Run"
            )
            if not model_name:
                entry["reason"] = "Could not map saved predictions to the ablation ID."
    else:
        report["sensitivity_sweeps"]["prediction_manifest_status"] = "Not Run"
    measured = [
        entry for entry in report["configurations"]
        if entry["status"] == "measured"
    ]
    report["experiment_executed"] = bool(measured)
    report["status"] = (
        "measured" if len(measured) == len(CONFIGURATIONS) else
        "partial" if measured else "Not Run"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if measured else 2


if __name__ == "__main__":
    raise SystemExit(main())
