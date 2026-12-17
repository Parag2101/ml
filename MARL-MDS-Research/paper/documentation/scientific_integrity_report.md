# Consolidated evidence manifest

| Paper claim | Evidence source | Status |
|---|---|---|
| NewsSumm release is 348,766 rows with 348,760 non-empty summaries | `reports/data_audit.md`; `reports/data_audit.json` | Measured |
| NewsSumm has no explicit event/cluster identifiers or verified MDS clusters | `reports/cluster_validation.md`; `reports/mds_suitability.md` | Measured |
| NewsSumm test fallback has 34,553 rows and one document per row | `reports/benchmark_report.json`; `src/evaluation/run_evaluation.py` | Measured |
| Test split has exact train/test overlap 13 and validation/test overlap 2 | `reports/benchmark_report.json` | Measured |
| Agent 3 ran no training and produced no SFT/RL checkpoint | `reports/training_gate.md`; `outputs/training/sft/training_blocked.json` | Measured |
| PyTorch and Transformers are unavailable | `reports/training_gate.md`; `reports/reproducibility_report.json` | Measured |
| A1 is a deterministic budgeted packing baseline with actor-critic-compatible actions | `src/agents/hamilton_packing/selection_policy.py`; `docs/mathematical_formulation.md` | Implemented |
| A2 uses cross-document attention, exact entity alignment and unresolved contradiction candidates | `src/agents/cross_document/`; `docs/mathematical_formulation.md` | Implemented |
| A3 has an optional pretrained backbone and explicit extractive fallback | `src/agents/faithful_generator/`; `reports/evidence/pilot/run_manifest.json` | Implemented |
| PPO, REINFORCE, actor-critic and GAE interfaces exist but received no real data | `src/reinforcement_learning/`; `reports/training_gate.md` | Implemented but unexecuted |
| Reward weights are 0.30 ROUGE, 0.20 semantic, 0.25 factuality, 0.15 coverage, 0.05 redundancy and 0.05 length | `src/rewards/combined_reward.py` | Implemented as an interface/config; not measured |
| Baseline checkpoints are candidates only; no local load or parameter count was verified | `configs/evaluation/baselines.yaml`; `outputs/tables/model_configurations.csv` | Blocked |
| No ROUGE, BERTScore, factuality, coverage, ablation or significance experimental values | `reports/benchmark_report.json`; `reports/ablation_report.json`; `reports/statistical_analysis.md` | Blocked |
| Human evaluation remains pending | `src/evaluation/human_evaluation/annotation_protocol.md` | Pending |

## Claim boundary

Implementation status and experimental status are deliberately separated.
Architecture and interfaces are supported by source code. Experimental
performance is supported only by measured run artifacts; none exists for
MARL-MDS or its six baselines.
