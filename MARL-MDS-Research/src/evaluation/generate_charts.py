"""Refuse chart creation unless a real measured-results file is supplied."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures/evaluation"))
    args = parser.parse_args()
    if args.results is None or not args.results.is_file():
        report = {
            "status": "Not Run",
            "gate_status": "blocked",
            "charts_generated": 0,
            "reason": "No measured result file exists; no empirical charts were generated.",
        }
    else:
        payload = json.loads(args.results.read_text(encoding="utf-8"))
        if payload.get("results_measured") is not True:
            report = {
                "status": "Not Run",
                "gate_status": "blocked",
                "charts_generated": 0,
                "reason": "Measured-result flag is false; no charts were generated.",
            }
        else:
            report = {
                "status": "Not Run",
                "gate_status": "unimplemented",
                "charts_generated": 0,
                "reason": "Chart implementation requires the final measured schema.",
            }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "chart_status.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
