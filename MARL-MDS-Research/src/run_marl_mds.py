"""Run inference on a bounded number of Agent 1 JSONL examples."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from coordination.orchestrator import load_orchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--input", type=Path, default=Path("data/splits/train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/pilot/generations.jsonl"))
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--log", type=Path, default=Path("outputs/pilot/pipeline.log"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/pilot/run_manifest.json"))
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    pipeline = load_orchestrator(args.config, args.log)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    failures = []
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            if len(outputs) + len(failures) >= args.limit:
                break
            try:
                result = pipeline.run(json.loads(line))
                target.write(json.dumps(result, ensure_ascii=False) + "\n")
                outputs.append(result)
            except Exception as exc:
                logging.getLogger("marl_mds").exception("Pilot example failed")
                failures.append({"error": type(exc).__name__, "message": str(exc)})
    if not outputs:
        raise RuntimeError(f"No records succeeded from {args.input}; failures={failures}")
    generation_config_path = args.output.parent / "generation_config.json"
    pipeline.generator.config.save(generation_config_path)
    pipeline.save_manifest(args.manifest, {
        "config_path": str(args.config),
        "effective_config": pipeline.configuration,
        "generation_config_path": str(generation_config_path),
        "limit": args.limit,
    }, outputs)
    print(json.dumps({
        "processed": len(outputs),
        "failed_examples": failures,
        "generation_modes": sorted({item["generation"]["generation_mode"] for item in outputs}),
        "rl_trained": False,
        "mds_gold_clusters_available": False,
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
