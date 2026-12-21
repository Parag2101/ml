# 5. Results

No full-test model benchmark, production SFT/RL, or A0-A7 ablation was
executed. The current gate blocks benchmark eligibility because data
provenance and cluster/gold linkage are unverified.

| Item | Measured result |
|---|---:|
| Multi-News split rows (train/validation/test) | 41,417 / 5,240 / 5,262 |
| Exact train/validation, train/test, validation/test overlap | 0 / 0 / 0 |
| Source provenance / license / cluster-gold verification | Not Run |
| Production SFT/RL and MARL-MDS checkpoint | Not Run / none |
| Full seven-model benchmark and A0-A7 | Not Run |
| BART ROUGE-1/2/L F1, one example | 0.2315 / 0.0583 / 0.1158 (pilot-only) |
| BERTScore, NLI/factuality, efficiency, statistics, human evaluation | Not Run |

The pilot values are historical one-example smoke metrics and are not
eligible as a validated MDS benchmark. No generalization, superiority, or
causal ablation claim is made.