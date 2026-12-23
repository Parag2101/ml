# Multi-News reports

- `training_gate.json` records both split structure and the current source
  provenance gate. Prepared splits are structurally usable but are blocked for
  research MDS use until upstream provenance, license, event-cluster semantics,
  and cluster-level gold linkage are independently verified.
- `roadmap3_audit/benchmark_report.json` is the current evaluation gate. It
  records models as `Not Run` when provenance, hardware, license confirmation,
  or checkpoints block execution.
- `benchmark_report.json` and `benchmark_report.md` are the earlier bounded
  smoke snapshot. Their structural-eligibility field predates the hard
  provenance gate; they are retained as historical pilot evidence, not the
  current benchmark status.
- `predictions/bart.jsonl` and `pilot_only_bart_metrics.json` are pilot-only
  engineering evidence. `outputs/tables/baseline_results.csv` retains the
  measured one-example BART row with `pilot-only` status; all other model rows
  are `Not Run`. None supports comparative claims.
