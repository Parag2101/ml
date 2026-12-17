# 07 - Ablation study

**No ablation was executed.** `src/evaluation/ablation/run_ablation.py` writes a blocked report; it does not disable a component, retrain a system, or calculate deltas. There is no valid MDS split, trained checkpoint, or measured reward set.

| Required experiment | Status | Missing evidence |
|---|---|---|
| A0 Complete model | BLOCKED | Verified MDS data and trained checkpoint |
| A1 SFT-only / no RL | BLOCKED | Same valid data, comparable trained checkpoint |
| A2 Without A1 | BLOCKED | Actual switch/configuration and retraining |
| A3 Without A2 | BLOCKED | Actual switch/configuration and retraining |
| A4 Without generator RL | BLOCKED | Integrated A3 policy and controlled training |
| A5 Without factuality reward | BLOCKED | Measured factuality channel and reward integration |
| A6 Without coverage reward | BLOCKED | Integrated objective and controlled retraining |
| A7 Without redundancy penalty | BLOCKED | Integrated objective and controlled retraining |
| A8 Without shared reward | BLOCKED | Implemented team/local reward comparison |

Evaluation code also lists `without_kl` and `independent_agents` candidates, but they are labels, not completed experimental configurations. No outcome, delta, or causal interpretation can be reported.
