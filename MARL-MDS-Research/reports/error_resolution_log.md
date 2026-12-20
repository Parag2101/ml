# Audit repairs and remaining issues

## Re-audit correction — 2026-12-20

- The earlier `training_blocked.json` captured a NewsSumm scan from `data/splits/`;
  it did not describe the separate prepared Multi-News files in `data/multinews/`.
  The original file is preserved at
  `reports/archive/training_blocked_pre_audit_20261220.json`. The active gate now
  scans Multi-News data and reports eligibility separately from actual training.
- The stale root `reports/training_gate.{json,md}` snapshots are preserved under
  `reports/archive/` and replaced by the current Multi-News gate. The generic root
  `reports/benchmark_report.{json,md}` is explicitly labeled as a historical
  NewsSumm-only snapshot; the bounded Multi-News BART smoke remains separately
  identified and is not promoted to a full benchmark.
- Current gate evidence: 41,417 train, 5,240 validation, and 5,262 test rows;
  zero exact train/validation, train/test, or validation/test ID, cluster, and
  document-text overlap. This does not independently prove source authenticity:
  the local raw directory contains NewsSumm, not the upstream Multi-News source
  files.
- The preparation script now writes every excluded source row and duplicate
  document to `excluded_rows.jsonl`, with source row IDs and reasons. Existing
  prepared files were not regenerated because their upstream source files are
  unavailable.
- A deterministic CPU smoke passed; it used extractive fallback, a randomly
  initialized tiny BART, and synthetic PPO environments. It is not SFT/RL training
  or a benchmark. No trained checkpoint or test-set prediction run was created.

## Repairs applied

| Issue | Repair | Verification |
|---|---|---|
| Evaluation gate assumed a fixed one-document row | Count actual documents from test JSONL and report average | Evaluation gate rerun |
| Recorder limit was tied to successful rows; failures were omitted | Limit attempts, persist failure rows, reject empty predictions | Focused evaluation tests |
| Missing truncation metadata was reported as not truncated | Track known and unknown truncation separately | Focused evaluation tests |
| Empty IDs/text could create false contamination matches | Ignore missing IDs and empty normalized text hashes | Contamination report regenerated |
| Split grouping used raw text hashes | Normalize NFKC, markup, case, whitespace, and missing values | Focused split-key tests |
| Evaluation used hard-coded train/validation locations | Added CLI paths for both inputs | CLI help and gate run |
| GPU absence was asserted from unavailable tools | Report GPU as unverified when Torch and `nvidia-smi` are unavailable | Evaluation report regenerated |
| ROUGE-Lsum absent | Implemented summary-level LCS union score | Metric tests |
| Coverage/readability names implied stronger validity than implemented | Added definitions and limitations to metric docstrings | Source review and tests |
| Publication builder dropped tables and left citation keys raw | Preserve tables/math and convert citation keys in LaTeX; render DOCX tables | Publication tests and regenerated artifacts |

## Remaining blockers

- NewsSumm has no verified event clusters or cluster-aligned references. The
  separate prepared Multi-News rows pass structural and exact-overlap checks, but
  upstream source files are unavailable for independent provenance verification.
- No trained SFT/MARL checkpoint or full-test prediction set exists. A one-example
  BART smoke result exists and is not a comparative benchmark.
- The runtime has Torch and Transformers but is CPU-only; CUDA and GPU memory
  metrics are unavailable.
- No paired full-test baseline/ablation run, source-grounded factuality evaluation,
  bootstrap confidence intervals, multiple-comparison correction, or human
  evaluation was run.
- TeX compilation and visual review of DOCX are unavailable.
