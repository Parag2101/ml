# Consolidated evidence manifest

| Paper claim | Evidence source | Status |
|---|---|---|
| NewsSumm release is 348,766 rows with 348,760 non-empty summaries | `reports/data_audit.md`; `reports/data_audit.json` | Measured |
| NewsSumm has no explicit event/cluster identifiers or verified MDS clusters | `reports/cluster_validation.md`; `reports/mds_suitability.md` | Measured |
| NewsSumm split is single-document and unsuitable for MDS; historical generated row counts vary | `reports/04_dataset_audit.md`; `reports/cluster_validation.md` | Measured limitation |
| Historical NewsSumm split scan found 13 train/test, 2 validation/test and 8 train/validation intersecting keys | `reports/04_dataset_audit.md` | Historical |
| Agent 3 ran no training and produced no SFT/RL checkpoint | `reports/training_gate.md`; `outputs/training/sft/training_blocked.json` | Measured |
| Prepared Multi-News files pass the structural and exact-overlap gate; upstream provenance is not independently verified | `data/multinews/dataset_manifest.json`; `reports/evidence/data_integrity_2026-12-20/training_gate.json` | Measured structural gate |
| Prepared Multi-News exact train/validation, train/test and validation/test overlap is zero | `reports/evidence/data_integrity_2026-12-20/training_gate.json` | Measured |
| PyTorch and Transformers are installed; CUDA is unavailable and CPU is selected | `reports/evidence/data_integrity_2026-12-20/training_gate.json` | Measured |
| A1 is a deterministic budgeted packing baseline with actor-critic-compatible actions | `src/agents/hamilton_packing/selection_policy.py`; `docs/mathematical_formulation.md` | Implemented |
| A2 uses cross-document attention, exact entity alignment and unresolved contradiction candidates | `src/agents/cross_document/`; `docs/mathematical_formulation.md` | Implemented |
| A3 has an optional pretrained backbone and explicit extractive fallback | `src/agents/faithful_generator/`; `reports/evidence/pilot/run_manifest.json` | Implemented |
| PPO, REINFORCE, actor-critic and GAE interfaces exist but received no real data | `src/reinforcement_learning/`; `reports/training_gate.md` | Implemented but unexecuted |
| Reward weights are 0.30 ROUGE, 0.20 semantic, 0.25 factuality, 0.15 coverage, 0.05 redundancy and 0.05 length | `src/rewards/combined_reward.py` | Implemented as an interface/config; not measured |
| One BART smoke prediction has a measured ROUGE score; no full-test baseline comparison was run | `reports/multinews/benchmark_report.json`; `reports/baseline_results.csv` | Pilot only; full-test Not Run |
| BERTScore, source-grounded factuality, paired bootstrap, multiple-comparison correction and ablations were not run | `reports/baseline_results.csv`; `reports/ablation_results.csv`; `reports/statistical_analysis.md` | Not Run |
| Human evaluation remains pending | `src/evaluation/human_evaluation/annotation_protocol.md` | Pending |

## Claim boundary

Implementation status and experimental status are deliberately separated.
Architecture and interfaces are supported by source code. Experimental
performance is supported only by measured run artifacts. There is no full-test
MARL-MDS result or comparative baseline result; the one-example BART smoke is not
a benchmark.
