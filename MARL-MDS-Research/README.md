# MARL-MDS Research

MARL-MDS Research is a modular prototype for cooperative, evidence-grounded
multi-document summarization. It contains the three-agent architecture, dataset
and training gates, offline inference, evaluation interfaces, publication
builders, audit evidence, and tests.

> **Honest status:** this is a working offline prototype, not a publication-ready
> trained MDS system. The checked-in NewsSumm release is single-document; it has no
> verified event/cluster identifiers and blocks MDS training. No learned MARL
> checkpoint or dataset-backed RL result is claimed.

## Submission status

| Area | Current status |
|---|---|
| Offline CPU inference | Working; deterministic extractive fallback is available without optional ML packages |
| Optional pretrained inference | Supported for BART/PEGASUS/T5-compatible encoder-decoder backbones |
| Three-agent architecture | Modular A1/A2/A3 implementation and A1 -> A2 -> A3 orchestration |
| Tests | `62/62` tests pass in the 2026-12-20 re-audit |
| Audit and evidence pipeline | Working; canonical evidence is under `reports/evidence/pilot/` and `reports/` |
| Multi-News MDS data | 41,417 train / 5,240 validation / 5,262 test rows pass the schema and exact-overlap gate; raw upstream files are absent, so source provenance was not independently reverified |
| SFT/MARL training | Not started; no trained MARL-MDS checkpoint or measured dataset-backed RL result |
| Baseline evaluation | No full comparative run; a one-example BART smoke was measured separately, and full-test scores are `NOT RUN` |

## Directory map

```text
MARL-MDS-Research/
├── configs/                    Agent, model, SFT, MARL, and evaluation configuration
├── data/
│   ├── raw/                    Original immutable source data and manifests
│   ├── processed/              Generated processed data (ignored from submissions if transient)
│   └── splits/                 Generated train/validation/test JSONL (ignored by default)
├── docs/                       Architecture, interfaces, training, evaluation, and math
├── literature/                 Literature inventory
├── outputs/
│   ├── figures/                Generated figures
│   ├── tables/                 Generated tables
│   └── training/               Training status and future checkpoints
├── paper/
│   ├── manuscript/             LaTeX, DOCX, sections, and bibliography
│   ├── figures/                Publication architecture/result figures
│   ├── tables/                 Publication table exports
│   ├── supplementary_material/ Supplementary submission material
│   └── documentation/          Evidence, reproducibility, and publication checklists
├── reports/
│   ├── archive/                Superseded/historical audit drafts
│   ├── evidence/pilot/         Verified pilot output, configuration, log, and manifest
│   ├── execution_logs/         Recorded test and execution evidence
│   ├── 11_training_readiness_followup.md
│   ├── FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md
│   └── test_results.json       Canonical test/evidence summary
├── src/
│   ├── agents/
│   │   ├── hamilton_packing/   A1 salience, encoder, redundancy, and selection policy
│   │   ├── cross_document/     A2 encoding, alignment, attention, conflicts, and fusion
│   │   └── faithful_generator/ A3 backbone, context adapter, evidence decoder, and generation
│   ├── coordination/           Orchestrator and message schemas
│   ├── training/               SFT and MARL entry points and data/training gates
│   ├── reinforcement_learning/ PPO, actor-critic, trainers, environments, and checkpoints
│   ├── rewards/                Combined and component reward functions
│   ├── evaluation/             Inference, baselines, ablations, metrics, and statistics
│   ├── publication/            Manuscript and publication builders
│   ├── utils/ and common.py    Shared utilities
│   └── run_marl_mds.py         Single-document/single-example offline inference entry point
└── tests/                      Unit and integration test suite
```

Canonical submission navigation is in
[SUBMISSION_OVERVIEW.md](SUBMISSION_OVERVIEW.md), with architecture detail in
[docs/architecture.md](docs/architecture.md) and the complete audit in
[reports/FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md](reports/FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md).

## Setup

From this directory:

```powershell
python -m pip install -r requirements.txt
```

Optional pretrained or publication dependencies are separate:

```powershell
python -m pip install -r requirements-optional.txt
python -m pip install -r requirements-evaluation.txt
python -m pip install -r requirements-publication.txt
```

## Run tests

```powershell
python -m pytest -q
```

The 2026-12-20 `62/62` test result is recorded in
[reports/evidence/data_integrity_2026-12-20/pytest_summary.json](reports/evidence/data_integrity_2026-12-20/pytest_summary.json).
The current gate/smoke evidence is under
[reports/evidence/data_integrity_2026-12-20/](reports/evidence/data_integrity_2026-12-20/).

## Run single-document offline inference

The provided JSONL entry point accepts single-document examples and can use the
extractive fallback when optional model dependencies or weights are unavailable:

```powershell
python src/run_marl_mds.py --input data/splits/train.jsonl --limit 1
```

For the preserved pilot run, use:

```powershell
python src/run_marl_mds.py `
  --input data/splits/train.jsonl `
  --output reports/evidence/pilot/generations.jsonl `
  --log reports/evidence/pilot/pipeline.log `
  --manifest reports/evidence/pilot/run_manifest.json `
  --limit 1
```

This command does not perform MDS training or change `rl_trained`. It reads only the
requested training split and writes local inference evidence. The `generation_mode`
field must be checked before outputs are described as abstractive.

## Training gate and limitations

Before SFT or MARL work, run:

```powershell
python src/training/check_training_data.py `
  --train data/multinews/train.jsonl `
  --validation data/multinews/validation.jsonl `
  --test data/multinews/test.jsonl `
  --output-dir reports/multinews
```

The gate requires usable cluster rows and zero held-out exact ID, cluster, and
document-text overlap. The checked-in Multi-News JSONL files pass this schema and
overlap check; the upstream source files used to generate them are not present in
`data/raw/`, so the gate does not independently establish upstream provenance.
The files contain 5,262 test rows; references to 5,594 are stale. Training remains
`training_started=false` until an actual run produces its own result artifacts.
Gate files are written to:

- [reports/multinews/training_gate.json](reports/multinews/training_gate.json)
- [reports/multinews/training_gate.md](reports/multinews/training_gate.md)

Run the bounded, explicitly synthetic training/PPO smoke checks with:

```powershell
python src/training/smoke_test.py `
  --train data/multinews/train.jsonl `
  --validation data/multinews/validation.jsonl `
  --test data/multinews/test.jsonl `
  --output-dir reports/multinews `
  --seed 13
```

The report distinguishes this smoke from production SFT/MARL training and
benchmark results.

Do not represent single-document SFT, synthetic PPO, checkpoint smoke tests, or
extractive fallback output as trained MDS or validated learned MARL.

## Data acquisition and audit

The original NewsSumm workbook source, integrity verification, dataset statistics,
duplicate analysis, split status, and data limitation reports are documented in
[docs/evaluation.md](docs/evaluation.md),
[reports/04_dataset_audit.md](reports/04_dataset_audit.md), and
[reports/11_training_readiness_followup.md](reports/11_training_readiness_followup.md).
The Multi-News preparation script writes source-row/document exclusions to
`excluded_rows.jsonl` with reason counts in its manifest. The currently checked-in
prepared files predate that log, and their upstream source files are unavailable
locally, so historical excluded-row identities cannot be reconstructed here.

## Canonical report selection

Use these files for submission:

- [SUBMISSION_OVERVIEW.md](SUBMISSION_OVERVIEW.md)
- [reports/FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md](reports/FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md)
- [reports/11_training_readiness_followup.md](reports/11_training_readiness_followup.md)
- [reports/test_results.json](reports/test_results.json)
- [reports/evidence/pilot/](reports/evidence/pilot/)

Historical drafts are grouped under [reports/archive/](reports/archive/) and must
not override the canonical findings above.
