# Project audit testing report

## Current re-audit — 2026-12-20

- Full suite: **62 passed, 0 failed** (`python -m pytest -q`).
- Prepared Multi-News data gate: eligible; 41,417 train / 5,240 validation rows;
  5,262 test rows; zero exact overlap across all split pairs.
- Deterministic CPU smoke: passed, but used extractive fallback, a randomly
  initialized tiny BART and synthetic PPO environments. It is not production
  training or benchmark evidence.
- The upstream Multi-News files are absent; source provenance is not independently
  verified. Full-test SFT/RL, baseline comparisons, ablations and statistical
  analysis were not run.
- Persistent evidence: `reports/evidence/data_integrity_2026-12-20/`.

The historical test and NewsSumm gate findings below are retained for audit
context; they do not represent the current Multi-News gate.

## Historical NewsSumm test results

- Focused audit/evaluation tests: **12 passed**.
- Final complete suite: **53 passed**.
- Publication conversion tests: **6 passed** after regeneration.
- Final Python compile check: `python -m compileall -q src tests` succeeded.
- `git diff --check` succeeded at the time checked.
- Evaluation gate ran against current splits and emitted a blocked report.
  Its non-zero exit status is expected because the benchmark prerequisites fail.

## Gate evidence

The gate observed 34,553 test examples, mean one document per example, one
missing reference, and zero verified MDS clusters. It found 13 train/test,
2 validation/test, and 8 train/validation intersecting ID/text-hash keys.
These counts do not necessarily equal unique example-pair counts. No benchmark
predictions or scores were measured.

## Reproducible commands

From the repository root:

```powershell
python -m pytest
python -m compileall -q src tests
python src\evaluation\run_evaluation.py
```

The evaluation command is expected to return a blocked status until data,
checkpoint, and runtime prerequisites are provided.
