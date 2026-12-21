"""Gate ablations until controlled trained configurations exist."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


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
    args = parser.parse_args()
    report = {
        "status": "blocked",
        "experiment_executed": False,
        "reason": (
            "Source provenance and cluster-level gold linkage are unverified; "
            "no integrated MARL checkpoint or saved predictions exist."
        ),
        "configurations": [
            {"id": ablation_id, "name": name, "status": "Not Run",
             "reason": "No controlled retraining or model checkpoint."}
            for ablation_id, name in CONFIGURATIONS
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
