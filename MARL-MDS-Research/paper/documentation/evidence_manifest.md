# Consolidated evidence manifest

| Paper claim | Evidence source | Status |
|---|---|---|
| NewsSumm is the roadmap-primary dataset target; checked-in cluster/gold linkage is not verified | Zenodo record 17670865; `configs/datasets.yaml` | Partial |
| Multi-News is a separate active-checkout candidate; splits contain 41,417 / 5,240 / 5,262 rows | `data/multinews/dataset_manifest.json` | Structurally checked |
| Prepared Multi-News upstream provenance, license, cluster semantics, and gold linkage are not verified | `data/multinews/dataset_manifest.json`; `src/training/provenance.py` | Not Run / blocked |
| Current exact train/validation/test overlap is reported by the active gate | `reports/multinews/training_gate.json` | Measured; does not establish provenance |
| Production SFT/RL training and a trained MARL-MDS checkpoint do not exist | `outputs/training/sft/training_blocked.json`; `reports/training_gate.json` | Not Run |
| Runtime is Python 3.12.10 and PyTorch CPU-only; CUDA/GPU unavailable | `reports/environment.json` | Measured |
| A1/A2/A3 are implemented inference modules with heuristic limitations and no integrated learned-agent training | `src/agents/`; `src/coordination/orchestrator.py`; `src/training/train_marl.py` | Implemented partially |
| PPO/REINFORCE helpers and reward components are interfaces/smoke-tested, not production MDS training | `src/reinforcement_learning/`; `src/rewards/`; `reports/03_reinforcement_learning_audit.md` | Not Run |
| One BART example exists as pilot-only evidence and is excluded from benchmark comparisons | `reports/multinews/predictions/bart.jsonl`; `reports/multinews/pilot_only_bart_metrics.json` | pilot-only |
| Current seven-model gate, A0-A7, BERTScore/NLI, robustness, statistics, and human evaluation | `reports/multinews/roadmap3_audit/benchmark_report.json`; `reports/multinews/roadmap3_audit/ablation_report.json` | Not Run |
| Author identity, affiliations, funding, COI, and AI-use declaration | `paper/manuscript/sections/declarations.md` | [AUTHOR TO CONFIRM] |

## Claim boundary

Implementation status and experimental status are deliberately separated.
Architecture and interfaces are supported by source code. No dataset-backed
MARL-MDS performance result is claimed. Historical pilot evidence is not a
comparative result.
