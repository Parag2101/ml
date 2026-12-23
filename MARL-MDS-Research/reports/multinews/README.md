# Multi-News reports

- Scope: these reports cover the prepared Multi-News active checkout only;
  NewsSumm remains the separate roadmap-primary target.
- `training_gate.json` is a retained earlier gate snapshot. The active gate is
  `../roadmap4/training_gate.json`. Prepared splits are structurally usable but
  blocked for research MDS use until upstream provenance, license, event-cluster
  semantics, and cluster-level gold linkage are independently verified.
- `../roadmap4/benchmark_report.json` is the current evaluation gate. It
  records models as `Not Run` when provenance, hardware, license confirmation,
  or checkpoints block execution.
- `../../data/multinews/archive_checkout_reconciliation_20261223.json` explains the
  commit's 134-byte Git LFS pointer and the checksum-verified local hydrated
  payload. The committed validation/test blobs are LF-normalized while the
  Windows worktree uses the configured line-ending conversion.
- `benchmark_report.json` and `benchmark_report.md` are the earlier bounded
  smoke snapshot. Their structural-eligibility field predates the hard
  provenance gate; they are retained as historical pilot evidence, not the
  current benchmark status.
- `predictions/bart.jsonl` and `pilot_only_bart_metrics.json` are pilot-only
  engineering evidence. `outputs/tables/baseline_results.csv` retains the
  measured one-example BART row with `pilot-only` status; all other model rows
  are `Not Run`. None supports comparative claims.
