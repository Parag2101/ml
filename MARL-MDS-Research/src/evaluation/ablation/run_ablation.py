"""Gate ablations until controlled trained configurations exist."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


CONFIGURATIONS = (
    "complete_marl_mds",
    "without_a1",
    "without_a2",
    "without_a3",
    "without_rl",
    "without_factuality_reward",
    "without_coverage_reward",
    "without_redundancy_penalty",
    "without_kl",
    "independent_agents",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/ablation_report.json"))
    args = parser.parse_args()
    report = {
        "status": "blocked",
        "experiment_executed": False,
        "reason": "No verified MDS clusters, measured reward evaluators, or trained checkpoints.",
        "configurations": [
            {"name": name, "status": "not_run",
             "reason": "No controlled retraining or model checkpoint."}
            for name in CONFIGURATIONS
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
