# MARL-MDS Research

MARL-MDS Research is a modular prototype for cooperative, evidence-grounded
multi-document summarization. It contains the three-agent architecture, dataset
and training gates, offline inference, evaluation interfaces, publication
builders, audit evidence, and tests.

> **Honest status:** this is a working prototype, not a trained or publication-ready
> MDS system. NewsSumm is the roadmap-primary dataset target, but the checked-in
> workbook does not establish event-cluster membership or cluster-level gold links.
> Prepared Multi-News is a separate active-checkout candidate. In commit
> `0f991ff5f0344ff145d9c9fe460e2324c0918549`, the 134-byte train JSONL is a Git LFS
> pointer whose hydrated local payload is 533,950,494 bytes; see the
> [archive/checkout reconciliation](data/multinews/archive_checkout_reconciliation_20261223.json).
> Upstream provenance, licensing, native cluster semantics, and gold linkage remain
> unverified, so MDS training is blocked.

## Submission status

| Area | Current status |
|---|---|
| Offline CPU inference | Working; deterministic extractive fallback is available without optional ML packages |
| Optional pretrained inference | Supported for BART/PEGASUS/T5-compatible encoder-decoder backbones |
| Three-agent architecture | Modular A1/A2/A3 implementation and A1 -> A2 -> A3 orchestration |
| Tests | Prior full-suite result is in [reports/roadmap3_pytest.xml](reports/roadmap3_pytest.xml); current Roadmap 4 result is recorded in [reports/15_ROW_RECTIFICATION_LEDGER.md](reports/15_ROW_RECTIFICATION_LEDGER.md) |
| Audit and evidence pipeline | Working; canonical evidence is under `reports/evidence/pilot/` and `reports/` |
| Multi-News MDS data | Local hydrated payload: 41,417 / 5,240 / 5,262 rows; archive train entry is an LFS pointer; exact split overlap is zero; source provenance and cluster/gold validity are unverified |
| SFT/MARL training | Not started; no trained MARL-MDS checkpoint or measured dataset-backed RL result |
| Baseline evaluation | No full comparative run; one BART example is pilot-only; current gate is [reports/roadmap4/benchmark_report.json](reports/roadmap4/benchmark_report.json) |

NewsSumm is the primary target recorded in the roadmap; Multi-News is the
separately labeled dataset in this checkout. The role and gate configuration is in
[configs/datasets.yaml](configs/datasets.yaml). Optional CNN/DailyMail and Newsroom
checks remain `Not Run`.

## Directory map

```text
MARL-MDS-Research/
├── configs/                    Agent, model, SFT, MARL, and evaluation configuration
├── data/
│   ├── raw/                    Checked-in NewsSumm workbook and source manifest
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
[docs/architecture.md](docs/architecture.md), the module-to-roadmap map in
[docs/module_to_roadmap.md](docs/module_to_roadmap.md), and reproducible environment
notes in [docs/reproducible_environment.md](docs/reproducible_environment.md).
The complete audit is in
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

The current full-suite execution is recorded in
[reports/roadmap3_pytest.xml](reports/roadmap3_pytest.xml) and summarized in the
[rectification ledger](reports/14_ROW_RECTIFICATION_LEDGER.md). The dated
`reports/execution_logs/pytest_20261208.md` log is historical.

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

The gate requires structural MDS rows, matching checksums for declared source files,
verified source provenance and licensing, verified cluster/gold linkage, and zero
held-out split overlap. The checked-in Multi-News manifest and JSONL files contain
5,262 test rows, but upstream source files are absent and provenance checks block
training. Training remains `training_started=false` until an actual run produces
its own result artifacts. Gate files are written to:

- [reports/multinews/training_gate.json](reports/multinews/training_gate.json)
- [reports/multinews/training_gate.md](reports/multinews/training_gate.md)

Run the bounded, explicitly synthetic training/PPO smoke checks with:

```powershell
python src/training/smoke_test.py `
  --synthetic-fixture `
  --output-dir reports/roadmap4/smoke `
  --seed 13
```

The checked-in prepared dataset fails the upstream provenance gate, so the
reproducible smoke uses a tiny, checksummed synthetic fixture. Its report is
explicitly `smoke_only_not_benchmark`; it does not train production SFT/MARL or
support dataset-backed metrics. Current benchmark eligibility is in
[reports/roadmap4/benchmark_report.json](reports/roadmap4/benchmark_report.json).

Do not represent single-document SFT, synthetic PPO, checkpoint smoke tests, or
extractive fallback output as trained MDS or validated learned MARL.

## Data acquisition and audit

The NewsSumm workbook integrity, dataset statistics, duplicate analysis, split
status, and data limitation reports are documented in
[docs/evaluation.md](docs/evaluation.md),
[reports/04_dataset_audit.md](reports/04_dataset_audit.md), and
[reports/11_training_readiness_followup.md](reports/11_training_readiness_followup.md).
The Multi-News preparation script writes source-row/document exclusions to
`excluded_rows.jsonl` with reason counts in its manifest and refuses to overwrite
existing outputs. The checked-in prepared files predate that log, and upstream
source files are unavailable locally, so historical excluded-row identities cannot
be reconstructed here.

The Python requirement files express minimum-version ranges, not a tested lockfile.
No exact pins were added without a verified target environment. Node's
`package.json` and `package-lock.json` live only in the parent `ml/` repository and
are unrelated to this Python/LaTeX project; see
[docs/reproducible_environment.md](docs/reproducible_environment.md).

## Canonical report selection

Use these files for submission:

- [SUBMISSION_OVERVIEW.md](SUBMISSION_OVERVIEW.md)
- [reports/FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md](reports/FINAL_COMPREHENSIVE_PROJECT_AUDIT_REPORT.md)
- [reports/11_training_readiness_followup.md](reports/11_training_readiness_followup.md)
- [reports/roadmap3_pytest.xml](reports/roadmap3_pytest.xml)
- [reports/evidence/pilot/](reports/evidence/pilot/)
- [reports/14_ROW_RECTIFICATION_LEDGER.md](reports/14_ROW_RECTIFICATION_LEDGER.md)
- [reports/15_ROW_RECTIFICATION_LEDGER.md](reports/15_ROW_RECTIFICATION_LEDGER.md)
- [MARL-MDS_manuscript.pdf](MARL-MDS_manuscript.pdf)

Historical drafts are grouped under [reports/archive/](reports/archive/) and must
not override the canonical findings above.
