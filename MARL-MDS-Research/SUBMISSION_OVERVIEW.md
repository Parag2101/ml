# Submission overview

## What is included

This submission contains a modular prototype with:

- Offline CPU inference and an explicit extractive fallback.
- Agent 1 Hamilton packing, Agent 2 cross-document evidence handling, and Agent 3
  faithful-generation interfaces.
- JSONL schemas and an A1 -> A2 -> A3 orchestrator.
- Dataset, training, evaluation, and publication gates.
- Reproducible test, audit, pilot, and report artifacts.

## What is not claimed

- The local NewsSumm data is single-document and has no verified event clusters.
- The prepared Multi-News splits pass the current MDS schema and exact-overlap
  gates, but the upstream source files are absent and their provenance has not been
  independently reverified.
- MDS training has not been run; there is no durable MDS/SFT checkpoint.
- RL utilities exist, but the three inference agents are not end-to-end trainable in
  the submitted prototype.
- `rl_trained=false` is the current inference status.
- No benchmark quality, baseline superiority, ablation, convergence, statistical,
  factuality, or human-evaluation result is claimed.

## Reproduction

```powershell
python -m pytest -q
python src/run_marl_mds.py --input data/splits/train.jsonl --limit 1
```

Training eligibility can be checked without starting training:

```powershell
python src/training/check_training_data.py
```

## Canonical evidence

| Artifact | Purpose |
|---|---|
| [README.md](README.md) | Repository and command overview |
| [docs/architecture.md](docs/architecture.md) | Module and execution architecture |
| [reports/FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md](reports/FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md) | Canonical final audit |
| [reports/11_training_readiness_followup.md](reports/11_training_readiness_followup.md) | Verified fixes and training decision |
| [reports/test_results.json](reports/test_results.json) | Test and pilot evidence |
| [reports/evidence/pilot/](reports/evidence/pilot/) | Preserved pilot output and manifest |
| [reports/training_gate.json](reports/training_gate.json) | Dataset/training eligibility result |
