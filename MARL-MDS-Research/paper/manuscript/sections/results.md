# 8. Results

No full-test model benchmark was executed. One BART test-example smoke
prediction is recorded separately and must not be interpreted as a
comparative result.

| Item | Result |
|---|---|
| Prepared Multi-News rows (train/validation/test) | 41,417 / 5,240 / 5,262 |
| Multi-News schema gate | Eligible; upstream provenance not independently reverified |
| Exact train/validation, train/test, validation/test overlap | 0 / 0 / 0 |
| Production SFT/RL training and checkpoints | NOT RUN / none |
| BART smoke, N=1, ROUGE-1/2/L F1 | 0.2315 / 0.0583 / 0.1158 |
| BART smoke latency / input truncated | 25.13 s / yes |
| Full-test baseline comparison, BERTScore, factuality, ablations and significance | NOT RUN |

The pilot prediction is saved in `reports/multinews/predictions/bart.jsonl`;
its source is `reports/multinews/benchmark_report.json`. No quality or
generalization claim should be inferred from this one example.