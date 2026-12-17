# Benchmark evaluation report

**Status:** blocked

## Execution decision

No baseline or MARL-MDS benchmark run was started because:

- The original NewsSumm release has zero verified event-level clusters.
- No production dataset-backed SFT/RL model checkpoint exists.
- Verified MDS gate: `eligible`.
- Torch: `True`; Transformers: `True`.
- GPU: `not available or not detected`.
- CNN/DailyMail and Newsroom are not present with verified local splits.

## Dataset characteristics

- Test examples: 5594
- Average documents per example: 2.767787
- Average source length: 1825.282982
- Average reference length: 225.872363
- Classification: MDS

## Split contamination

- Train/test overlap: 0
- Validation/test overlap: 0
- Train/validation overlap: 0
- Counts are intersecting ID/text-hash keys, not necessarily unique example pairs.
- Contamination detected: False

## Scientific integrity

All prediction, metric, table, chart, ablation, and significance values remain unmeasured. No fabricated baseline checkpoints or experimental scores are reported.
