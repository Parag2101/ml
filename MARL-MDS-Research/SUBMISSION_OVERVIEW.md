# Submission overview

## What is included

This submission contains a modular prototype with:

- Offline CPU inference and an explicit extractive fallback.
- Agent 1 Hamilton packing, Agent 2 cross-document evidence handling, and Agent 3
  faithful-generation interfaces.
- JSONL schemas and an A1 -> A2 -> A3 orchestrator.
- Dataset, training, evaluation, and publication gates.
- Reproducible test, audit, pilot, and report artifacts.

## Dataset roles and gate status

- **Roadmap-primary:** NewsSumm, the Indian-English news dataset described by
  Zenodo record [17670865](https://doi.org/10.5281/zenodo.17670865). The checked-in
  workbook does not independently establish event-cluster membership or
  cluster-level reference linkage; scope flag
  `roadmap_primary_native_mds_candidate`; it is not admitted for MDS
  training/evaluation.
- **Active checkout candidate:** prepared Multi-News in `data/multinews/`.
  Split structure and exact overlap are recorded, but upstream source provenance,
  licensing, cluster semantics, and gold linkage are not verified. The strict gate
  therefore blocks use for MDS training/evaluation. Scope flag:
  `active_checkout_prepared_multinews_not_upstream_verified`. The committed
  134-byte train JSONL is a Git LFS pointer; its hydrated local payload and all
  split measurements are reconciled in
  [data/multinews/archive_checkout_reconciliation_20261223.json](data/multinews/archive_checkout_reconciliation_20261223.json).
- Optional CNN/DailyMail and Newsroom provenance/split checks are `Not Run`.

## Post-audit remediation milestones

Audit baseline: **2026-12-23**. No unsupported calendar deadlines are carried
forward; the remaining milestones are gated on external evidence and resources:

1. **Dataset gate:** obtain the authoritative source package and license, then
   verify native event clusters, cluster-level gold references, and exclusion
   records. `Not Run`.
2. **Frozen-split gate:** only after milestone 1, regenerate checksum-backed
   row-level split manifests and contamination scans. `Not Run`.
3. **Compute gate:** only after milestones 1-2, confirm licensed checkpoints and
   suitable GPU/VRAM before SFT, RL, baselines, or A0-A7. `Not Run`.
4. **Submission gate:** reconcile all tables, empirical figures, statistics,
   and claims to saved eligible predictions, then resolve author declarations.
   `Not Run`.

## What is not claimed

- No local dataset currently passes the complete MDS provenance and cluster/gold
  verification gate.
- MDS training is blocked; there is no durable MDS/SFT checkpoint.
- RL utilities exist, but the three inference agents are not end-to-end trainable in
  the submitted prototype.
- `rl_trained=false` is the current inference status.
- No benchmark quality, baseline superiority, ablation, convergence, statistical,
  factuality, or human-evaluation result is claimed.
- The one-example BART prediction is pilot-only, not a benchmark.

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
| [reports/roadmap4_pytest.xml](reports/roadmap4_pytest.xml) | Current Roadmap 4 test run |
| [reports/15_ROW_RECTIFICATION_LEDGER.md](reports/15_ROW_RECTIFICATION_LEDGER.md) | Roadmap 4 discrepancy resolution and blockers |
| [reports/roadmap4/benchmark_report.json](reports/roadmap4/benchmark_report.json) | Current hard-gated seven-model status |
| [reports/evidence/pilot/](reports/evidence/pilot/) | Preserved pilot output and manifest |
| [reports/roadmap4/training_gate.json](reports/roadmap4/training_gate.json) | Current dataset/training eligibility result |
| [paper/manuscript/pdf_build_report.json](paper/manuscript/pdf_build_report.json) | Current PDF renderer, page count, and reference checks |
