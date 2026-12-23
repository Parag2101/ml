# MARL-MDS module-to-roadmap map

This map describes the checkout layout and implementation status. It does not
assert that the absent `Write Project Roadmap_2.pdf` has been matched section by
section.

| Roadmap component | Checkout path | Observed implementation | Current status |
|---|---|---|---|
| A1 Hamilton packing | `src/agents/hamilton_packing/` | Deterministic heuristic selection, candidate/selected token counts, ratio and tokens-saved telemetry; optional encoder | Implemented baseline; counts use configured token counter; no learned policy |
| A2 cross-document handling | `src/agents/cross_document/` | Heuristic tensor attention, entity/date alignment, contradiction candidates | Implemented partially; PD-RoPE is config-gated and not implemented |
| A3 faithful generation | `src/agents/faithful_generator/` | Optional seq2seq generator and explicit extractive fallback | Inference path; SFT/KL anchoring and self-healing are config-disabled; no trained MARL-MDS checkpoint |
| Agent coordination | `src/coordination/orchestrator.py`, `src/coordination/schemas.py` | Sequential A1 → A2 → A3 inference and message contracts | Inference wiring only |
| SFT and dataset preflight | `src/training/train_sft.py`, `src/training/sft_trainer.py`, `src/training/provenance.py` | JSONL/schema, provenance, source-hash, license, cluster/gold, and hardware gates | Training blocked by unverified source evidence |
| MARL training | `src/training/train_marl.py`, `src/reinforcement_learning/` | Factory-driven generic policy/trainer utilities | Not wired end-to-end to the three inference agents |
| Reward composition | `src/rewards/` | Component interfaces and missing-component safeguards | No validated full reward evaluator in a production run |
| Baseline harness | `src/evaluation/run_evaluation.py`, `src/evaluation/model_loader.py` | Seven-model configuration and gated checkpoint probing | Full benchmark `Not Run` |
| A0–A7 ablations | `src/evaluation/ablation/run_ablation.py`, `src/evaluation/analyze_saved_predictions.py` | Reads optional per-ablation JSONL/CSV predictions and emits metrics/status; does not train or switch models | All A0–A7 and sensitivity sweeps `Not Run` |
| Metrics and statistics | `src/evaluation/analyze_saved_predictions.py`, `src/evaluation/metrics/`, `src/evaluation/statistical/` | Saved-prediction ROUGE, lexical/coverage/redundancy/compression proxies, efficiency fields, paired bootstrap/permutation and Holm correction | Provenance-gated analysis; current dataset metrics and comparisons `Not Run`; NLI `N/A` |
| Publication | `src/publication/build_publication.py`, `paper/manuscript/` | Ten-section journal-neutral draft and design/workflow figures | Exact roadmap subsection coverage `Not Run` |
| Hardware probe | `src/training/environment_info.py`, `src/evaluation/model_loader.py` | Runtime CUDA/GPU/VRAM checks | CPU-only; CUDA unavailable, GPU count 0, VRAM `N/A` |

KL/SFT anchoring and self-healing decoding remain explicitly disabled in
configuration until implemented and tested. Historical names `SAGE-MDS RL` and
`CoheraText-RL` are aliases only; the active model name is MARL-MDS.
