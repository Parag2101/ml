# MARL-MDS module-to-roadmap map

This map describes the checkout layout and implementation status. It does not
assert that the absent `Write Project Roadmap_2.pdf` has been matched section by
section.

| Roadmap component | Checkout path | Observed implementation | Current status |
|---|---|---|---|
| A1 Hamilton packing | `src/agents/hamilton_packing/` | Deterministic heuristic selection, approximate token telemetry, optional encoder | Implemented baseline; no learned policy |
| A2 cross-document handling | `src/agents/cross_document/` | Heuristic alignment/attention, surface entity/time handling, contradiction candidates | Implemented partially; PD-RoPE is not implemented |
| A3 faithful generation | `src/agents/faithful_generator/` | Optional seq2seq generator and explicit extractive fallback | Inference path; no trained MARL-MDS checkpoint |
| Agent coordination | `src/coordination/orchestrator.py`, `src/coordination/schemas.py` | Sequential A1 → A2 → A3 inference and message contracts | Inference wiring only |
| SFT and dataset preflight | `src/training/train_sft.py`, `src/training/sft_trainer.py`, `src/training/provenance.py` | JSONL/schema, provenance, source-hash, license, cluster/gold, and hardware gates | Training blocked by unverified source evidence |
| MARL training | `src/training/train_marl.py`, `src/reinforcement_learning/` | Factory-driven generic policy/trainer utilities | Not wired end-to-end to the three inference agents |
| Reward composition | `src/rewards/` | Component interfaces and missing-component safeguards | No validated full reward evaluator in a production run |
| Baseline harness | `src/evaluation/run_evaluation.py`, `src/evaluation/model_loader.py` | Seven-model configuration and gated checkpoint probing | Full benchmark `Not Run` |
| A0–A7 ablations | `src/evaluation/ablation/run_ablation.py` | Status-only report; no model switches/retraining | `Not Run` |
| Metrics and statistics | `src/evaluation/metrics/`, `src/evaluation/statistical/` | ROUGE/custom proxies and statistical utility functions | Full-test metrics, NLI, paired tests, and CIs `Not Run` |
| Publication | `src/publication/build_publication.py`, `paper/manuscript/` | Ten-section journal-neutral draft and design/workflow figures | Exact roadmap subsection coverage `Not Run` |
| Hardware probe | `src/training/environment_info.py`, `src/evaluation/model_loader.py` | Runtime CUDA/GPU/VRAM checks | CPU-only; CUDA unavailable, GPU count 0, VRAM `N/A` |

KL/SFT anchoring and self-healing decoding remain explicitly disabled in
configuration until implemented and tested. Historical names `SAGE-MDS RL` and
`CoheraText-RL` are aliases only; the active model name is MARL-MDS.
