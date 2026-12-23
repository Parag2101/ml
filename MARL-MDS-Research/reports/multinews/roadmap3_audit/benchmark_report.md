# Benchmark evaluation report

**Status:** blocked

## Execution decision

No benchmark predictions were measured because:

- MARL-MDS has no trained checkpoint.
- Verified MDS gate: `blocked` (Hugging Face alexfabbri/multi_news).
- Baseline checkpoint probes: `Not Run`.
- Torch: `True`; Transformers: `True`.
- Execution device: `cpu`; GPU: `unavailable`.
- Contamination detected: `False`.

## Measured baseline results

| Model | Status | N | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Truncated inputs |
|---|---|---:|---:|---:|---:|---:|

Unavailable checkpoints and failed models retain explicit reasons in `benchmark_report.json`; MARL-MDS and ablations remain unmeasured.

## Dataset characteristics

- Test examples: 5262
- Average documents per example: 2.686051
- Average source length: 1860.320981
- Average reference length: 227.598062
- Classification: MDS

## Split contamination

- Train/test overlap: 0
- Validation/test overlap: 0
- Train/validation overlap: 0
- Counts are intersecting ID/text-hash keys, not necessarily unique example pairs.
- Contamination detected: False

## Scientific integrity

All prediction, metric, table, chart, ablation, and significance values remain unmeasured. No fabricated baseline checkpoints or experimental scores are reported.
