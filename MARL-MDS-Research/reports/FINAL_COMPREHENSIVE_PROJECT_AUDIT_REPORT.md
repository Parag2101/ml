# Final comprehensive project audit

## Current re-audit correction — 2026-12-20

The remainder of this report is a historical 2026-12-08 snapshot. Current verified
workspace facts supersede its dataset and test conclusions:

- The NewsSumm workbook and `data/splits/` remain single-document-only. Separately,
  `data/multinews/` contains 41,417 train, 5,240 validation, and 5,262 test rows.
  All train/validation rows pass the MDS schema gate; exact ID, cluster, and
  document-text overlap counts are zero for every split pair.
- This establishes local schema/split properties, not upstream authenticity:
  `data/raw/` contains NewsSumm but not the Multi-News source files needed to
  independently reproduce the prepared splits.
- Current `python -m pytest -q`: 62 passed, 0 failed. The deterministic CPU smoke
  passed but used extractive fallback, a randomly initialized tiny BART, and
  synthetic PPO environments; it is not SFT/RL training or benchmark evidence.
- No production SFT/RL training, trained checkpoint, full-test predictions,
  full-test baseline, ablation, BERTScore/factuality evaluation, paired bootstrap,
  or multiple-comparison analysis was run. GPU/CUDA is unavailable; runtime is
  CPU-only.
- Current evidence is under `reports/evidence/data_integrity_2026-12-20/`.

**Audit date:** 2026-12-08  
**Project:** MARL-MDS Research  
**Verdict:** **FUNCTIONALLY OPERATIONAL PROTOTYPE (single-example SDS inference only)**  
**Publication readiness:** Not ready; the target MDS/RL research claims are not empirically validated.

## Executive summary

The repository contains a functioning sequential summarization prototype, multiple data/evaluation utilities, generic SFT and RL components, and a publication package. An offline CPU end-to-end run loaded cached `facebook/bart-large-cnn`, summarized one NewsSumm article, and wrote a JSONL result in 46.149 s. The run is single-document, had `rl_trained=false`, and does not establish MDS quality or learned MARL.

At the time of this historical audit, NewsSumm was the only audited dataset and its local representation had no verified event clusters. The current prepared Multi-News data passes structural and exact-overlap gates, but its upstream source files are unavailable locally and provenance remains unverified. Accordingly, no production MDS training, comparative full-test benchmark, or ablation can be claimed. A synthetic PPO step changed actor weights, and a synthetic trainer run verified checkpoint save/resume, but the actual trainer is generic/factory-driven and not connected to the three inference agents. The token-level PPO penalty sign was corrected and regression-tested.

The initial full pytest run produced **52 passed, 1 failed** because the fallback test assumed no pretrained backend. At that time the suite passed **55/55 in 68.43 s**; the current re-audit passed **62/62**.

## 1. Project overview

The Git repository root is the parent `ml` folder; the research project resides in `MARL-MDS-Research/`. The implemented project name is primarily **MARL-MDS**. It accepts JSONL article/document examples and writes structured JSONL output; it is not a web app.

## 2. System architecture (observed)

```mermaid
flowchart LR
  I[Input JSONL] --> V[Schema validation]
  V --> A1[A1 hashing features + heuristic salience + greedy packing]
  A1 --> A2[A2 cross-document similarity attention + surface heuristics]
  A2 --> A3[A3 pretrained BART/seq2seq inference]
  A3 --> O[Summary + lexical attribution + timings]
  A3 -. backend unavailable .-> F[Evidence-only extractive fallback]
  R[Reward helpers] -. not connected to policy trainer .-> O
  T[Generic PPO/A2C/REINFORCE trainer; external factory required]
```

Source trace: `src/run_marl_mds.py`, `src/coordination/orchestrator.py`, `src/coordination/schemas.py`, `src/agents/hamilton_packing/`, `src/agents/cross_document/`, `src/agents/faithful_generator/`.

## 3. Technology and environment

Windows 11; Python 3.12.10; CPU Intel i3-1005G1, 4 logical CPUs; RAM about 7.7 GiB. Installed: torch 2.15.0 CPU, Transformers 5.26.0, sentence-transformers 6.3.0, PyYAML 6.0.4, pandas 3.1.1, pyarrow 26.0.1, pytest 9.2.0, bert-score 0.3.13. CUDA/GPU and `nvidia-smi` unavailable. `accelerate`, `rouge-score`, and `psutil` absent. No Python lockfile; manifests are split by core/optional/evaluation/publication concerns.

## 4. Module implementation

See [02_module_implementation_audit.md](02_module_implementation_audit.md) and
[module_status.json](module_status.json). A1 is a working deterministic packer, not
an actor-critic policy in default inference. A2 performs masked similarity
aggregation and heuristic extraction; it does not implement PD-RoPE or learned
semantic conflict resolution. A3 uses a pretrained encoder-decoder with explicit
fallback and lexical candidate attributions; it has no trained RL policy or
factuality guarantee. Coordination sequences these modules but is not evidence of
multi-agent learning.

## 5. Reinforcement learning

Generic PPO, REINFORCE, actor-critic, GAE, environments and checkpoint helpers exist.
A synthetic CPU PPO update changed actor weights by L1 0.1599999; a two-episode
synthetic trainer run saved and resumed a temporary checkpoint. No NewsSumm training
was run. The MARL CLI needs an externally configured factory, and the repository does
not wire A1/A2/A3 into one trainable system. The reversed token-level PPO KL penalty
was corrected and regression-tested, but the helper remains unconnected to the
generator training path. Details:
[03_reinforcement_learning_audit.md](03_reinforcement_learning_audit.md).

## 6. NewsSumm dataset

Stored audit records report 348,766 source records, 348,749 non-empty articles, 348,760 non-empty summaries, 3,234 invalid rows, 40,190 excess exact duplicate article rows, zero verified clusters, and no event/cluster identifiers. The split JSONLs contain 279,549 train, 34,664 validation and 34,553 test examples; all MDS training gates fail because records are single-document. Test gate: 1.0 documents/example, one missing reference, no verified clusters. A fresh contamination rescan confirmed 13 train/test, 2 validation/test and 8 train/validation intersecting keys. See `04_dataset_audit.md`.

## 7. Functionality and tests

The offline one-example pilot succeeded: A1 selected 8/8 candidates at 204/768
approximate tokens, A2 handled one document, BART generated a 38-word summary,
total 46.149 s, zero failed rows, `rl_trained=false`. Output and manifest are under
[evidence/pilot/](evidence/pilot/). The historical `python -m pytest -q` run passed **55/55**; current run passed
**62/62**. Focused A3/PPO/training tests: 14 passed. Full details:
[05_functionality_testing_report.md](05_functionality_testing_report.md) and
[test_results.json](test_results.json).

## 8. Training and inference

Inference is operational in this environment using cached BART on CPU; default no-weights fallback also exists when the optional backend is unavailable. Training has not run. The MDS gate correctly prevents training on the released split. SFT code is present but no model was fine-tuned, and no project checkpoint exists. The 46-second one-row latency is a single machine observation, not a throughput or performance study.

## 9. Baselines

Six candidate baselines are configured: BART, PEGASUS, T5, LED, PRIMERA and BigBird-Pegasus. None was benchmarked. Proposed MARL-MDS has no trained checkpoint. All score columns remain blank in `baseline_results.csv`; no scores have been fabricated.

## 10. Ablations

No requested ablation ran. `run_ablation.py` emits `blocked`/`not_run` statuses and
does not implement component removal plus retraining. See
[07_ablation_study.md](07_ablation_study.md) and
[ablation_results.csv](ablation_results.csv).

## 11. Performance and efficiency

Only the local one-row BART pilot was timed: A1 0.00292 s, A2 0.01593 s, A3 46.12793 s, total 46.14911 s. CPU-only, one article, no comparison, peak memory or throughput data. No model quality metrics were calculated.

## 12. Scientific validity and novelty

The implementation is a composition of deterministic heuristics and pretrained summarization, with generic policy-learning utilities. Novelty is not established. The dataset does not support verified MDS, policy learning is not wired, and no valid baseline or statistical results exist. Metric helpers include lexical proxies; candidate attributions and number/entity heuristics must not be called factuality verification. Literature inventory is incomplete/unreviewed.

## 13. Publication readiness

Manuscript sections, DOCX/LaTeX, status tables and eight architecture PDFs exist. Results, baseline comparison, ablations, significance and human evaluation are unavailable. Experimental tables and convergence/performance figures are blocked. The audit PDF was not generated because no PDF generator was installed; the Markdown master is complete.

## 14. Defect register

Prioritized issues D01-D13 and evidence are in `10_defect_register_and_development_roadmap.md`. P0: unsuitable dataset for MDS and confirmed split overlap. P1: disconnected generic RL, no effective factuality reward, no empirical results. P2: stale evaluation reporting, proxy features and source corruption. P3: stale historical environment claims, literature review and PDF tooling gaps. The KL sign and fallback-test determinism issues are fixed.

## 15. Roadmap

1. Acquire verified event-cluster MDS data and group-disjoint splits.
2. Choose a precise MARL contribution and implement end-to-end agent-specific training.
3. Correct/test PPO KL semantics and validate reward channels.
4. Train and checkpoint under recorded configs/seeds.
5. Evaluate six baselines on identical held-out clusters.
6. Run controlled ablations, statistical analysis and human factuality review.
7. Verify literature/novelty and finalize evidence-backed paper artifacts.

## 16. Final assessment

**FUNCTIONALLY OPERATIONAL PROTOTYPE**, narrowly defined as a one-example single-document inference pipeline plus a structurally eligible prepared MDS split. It is **not** an experimentally validated MDS/RL system and is **not publication-ready**. Do not claim MDS benchmark results, learned multi-agent behavior, superiority, factuality, or convergence.

## 17. Evidence and appendix

- Full inventory: `reports/evidence/file_inventory.csv`.
- Environment snapshot: `reports/environment.json`.
- Historical unit/integration suite: 55/55 in `reports/execution_logs/pytest_20261208.md`; current suite: 62/62 in `reports/evidence/data_integrity_2026-12-20/pytest_summary.json`.
- End-to-end output/config/log: `reports/evidence/pilot/`.
- Dataset source data: `reports/data_audit.json`, `reports/data_audit.md`, split JSONLs and `data/splits/dataset_manifest.json`.
- Current source/config evidence: `src/reinforcement_learning/ppo.py`, `src/reinforcement_learning/multi_agent_trainer.py`, `src/training/train_marl.py`, `src/training/jsonl_dataset.py`, `src/evaluation/run_evaluation.py`, `src/evaluation/model_loader.py`, `configs/model.yaml`, `configs/training_marl.yaml`, `configs/evaluation/baselines.yaml`.
- Reproducible command: from `MARL-MDS-Research/`, run `python -m pytest -q`; current audited run passed 62/62.

## 18. Training-readiness follow-up (2026-12-08)

- Fixed token-level PPO reference penalty sign; added `tests/test_ppo.py` for gradient direction and padding masks.
- Made the extractive-fallback unit test independent of optional model availability.
- Added `MARL-MDS-Research/src` to VS Code/Pylance `python.analysis.extraPaths`; the Pylance import scan now has no unresolved project imports.
- Final suite: 55 passed. Synthetic trainer: 2 episodes, parameters changed, checkpoint saved (24,454 bytes in an automatically cleaned temporary directory), then resumed at episode 3. This was not an MDS training run.
- No durable model checkpoint or full-training log was created. The current prepared Multi-News data passes structural and exact-overlap checks; training was not started, no gate was bypassed, and source provenance remains unverified.
