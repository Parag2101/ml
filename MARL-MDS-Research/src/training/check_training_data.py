"""Scan train/validation JSONL and persist the MDS eligibility decision."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.environment_info import training_environment
from training.jsonl_dataset import DatasetGateError, scan_jsonl
from training.provenance import inspect_dataset_provenance
from evaluation.contamination import contamination


def audit_splits(train_path: Path, validation_path: Path, output_dir: Path,
                 test_path: Path | None = None,
                 manifest_path: Path | None = None) -> dict[str, Any]:
    manifest_path = manifest_path or train_path.parent / "dataset_manifest.json"
    provenance = inspect_dataset_provenance(manifest_path, require_clusters=True)
    result: dict[str, Any] = {
        "training_started": False,
        "status": "eligible" if provenance["verified"] else "blocked",
        "dataset_provenance": provenance,
        "training_progress": {
            "epochs_completed": 0,
            "episodes_completed": 0,
            "fraction_of_training_completed": 0.0,
        },
        "execution_environment": training_environment(),
        "modes": {},
    }
    for mode in ("mds", "single_document_sft"):
        result["modes"][mode] = {}
        for split, path in (("train", train_path), ("validation", validation_path)):
            try:
                scan = scan_jsonl(path, split, mode=mode)
                result["modes"][mode][split] = scan.as_dict()
            except DatasetGateError as exc:
                result["modes"][mode][split] = {
                    "error": str(exc),
                    "scan": exc.scan.as_dict() if exc.scan else None,
                }
                if mode == "mds":
                    result["status"] = "blocked"
    if test_path is not None:
        result["contamination"] = {
            "test_path": str(test_path),
            "status": "eligible",
        }
        try:
            overlap = contamination(train_path, validation_path, test_path)
        except (OSError, json.JSONDecodeError) as exc:
            result["contamination"].update({
                "status": "blocked",
                "error": f"{type(exc).__name__}: {exc}",
            })
            result["status"] = "blocked"
        else:
            result["contamination"].update(overlap)
            if overlap["contamination_detected"]:
                result["contamination"]["status"] = "blocked"
                result["status"] = "blocked"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "training_gate.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    markdown_path = output_dir / "training_gate.md"
    lines = [
        "# Training eligibility gate",
        "",
        f"- **Status:** {result['status']}",
        "- **Mode:** multi-document summarization",
        "- **Training started:** no",
        "- **Training completed:** 0 epochs, 0 episodes (0%)",
        f"- **ML runtime:** torch installed: "
        f"`{result['execution_environment']['torch_installed']}`, Transformers installed: "
        f"`{result['execution_environment']['transformers_installed']}`",
        f"- **GPU:** {result['execution_environment']['gpu_status']}",
        f"- **Source provenance:** {provenance['status']} (`{manifest_path}`)",
        "",
        "## Split scans",
        "",
        "| Mode | Split | Rows seen | Eligible rows | Exclusions |",
        "|---|---|---:|---:|---|",
    ]
    for mode, splits in result["modes"].items():
        for split, entry in splits.items():
            scan = entry.get("scan", entry)
            if scan:
                lines.append(
                    f"| {mode} | {split} | {scan['rows_seen']} | {scan['usable_rows']} | "
                    f"`{json.dumps(scan['skip_reasons'], sort_keys=True)}` |"
                )
            else:
                lines.append(
                    f"| {mode} | {split} | unavailable | unavailable | `{entry['error']}` |"
                )
    lines.extend([
        "",
        "Only records with at least two documents, an explicit cluster ID, and "
        "`cluster_ground_truth: true` are admitted. This scan does not infer clusters. "
        "Structural eligibility does not establish source provenance or gold-summary linkage.",
        "",
    ])
    if provenance["blockers"]:
        lines.extend(["## Provenance blockers", ""])
        lines.extend(f"- {reason}" for reason in provenance["blockers"])
        lines.append("")
    if test_path is not None:
        contamination_result = result["contamination"]
        lines.extend([
            "## Split contamination",
            "",
            f"- **Gate:** {contamination_result['status']}",
            f"- **Test split:** `{test_path}`",
        ])
        if "error" in contamination_result:
            lines.append(f"- **Scan error:** `{contamination_result['error']}`")
        else:
            lines.extend([
                f"- Train/test overlap: {contamination_result['train_test_overlap']}",
                f"- Validation/test overlap: {contamination_result['validation_test_overlap']}",
                f"- Train/validation overlap: {contamination_result['train_validation_overlap']}",
                f"- Contamination detected: `{contamination_result['contamination_detected']}`",
            ])
        lines.append("")
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/multinews/train.jsonl"))
    parser.add_argument("--validation", type=Path, default=Path("data/multinews/validation.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/multinews/test.jsonl"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    result = audit_splits(
        args.train, args.validation, args.output_dir, args.test, args.manifest
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "eligible" else 2


if __name__ == "__main__":
    raise SystemExit(main())
