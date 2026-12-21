# 07 - Ablation study

**No ablation was executed.** `src/evaluation/ablation/run_ablation.py` writes a status report; it does not disable a component, retrain a system, or calculate deltas. The prepared splits have not passed source-provenance, license, event-cluster, and cluster-gold verification, and no trained MARL-MDS checkpoint or saved predictions exist.

| Required experiment | Status | Missing evidence |
|---|---|---|
| A0 Complete MARL-MDS | Not Run | Verified MDS data, integrated training, checkpoint, saved predictions |
| A1 SFT-only / no RL | Not Run | Same valid data and comparable SFT checkpoint |
| A2 Without Hamilton Packing | Not Run | Switch, controlled retraining, checkpoint, predictions |
| A3 Without Cross-Document Aggregation | Not Run | Switch, controlled retraining, checkpoint, predictions |
| A4 Without generator RL | Not Run | Integrated A3 policy and controlled training |
| A5 Without factuality reward | Not Run | Validated factuality channel and controlled retraining |
| A6 Without coverage reward | Not Run | Integrated reward and controlled retraining |
| A7 Without redundancy penalty | Not Run | Integrated reward and controlled retraining |

KL-coefficient sensitivity, independent-agent comparisons, and other sensitivity sweeps are separate planned experiments, not additional A0–A7 cells. No outcome, delta, or causal interpretation can be reported.
