# Benchmark evaluation report

**Scope:** Historical NewsSumm-only gate snapshot. For the current prepared
Multi-News structural gate, see
`reports/evidence/data_integrity_2026-12-20/training_gate.json`. This report's
NewsSumm finding does not describe the separate `data/multinews/` files.

**Status:** blocked

## Execution decision

No baseline or MARL-MDS benchmark run was started because:

- The NewsSumm release has zero verified event-level clusters.
- Agent 3 saved no SFT/RL model checkpoint.
- Torch: `True`; Transformers: `True`.
- GPU: `not available or not detected`.
- CNN/DailyMail, Newsroom, and Multi-News are not present with verified splits.

## Dataset characteristics

- Test examples: 35681
- Average documents per example: 1.000000
- Average source length: 333.452622
- Average reference length: 95.710294
- Classification: single-document SDS

## Split contamination

- Train/test overlap: 0
- Validation/test overlap: 0
- Train/validation overlap: 0
- Counts are intersecting ID/text-hash keys, not necessarily unique example pairs.
- Contamination detected: False

## Scientific integrity

All prediction, metric, table, chart, ablation, and significance values remain unmeasured. No fabricated baseline checkpoints or experimental scores are reported.
