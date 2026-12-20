# 10 - Defect register and development roadmap

Effort estimates are engineering estimates, not measured durations. The follow-up made only the documented PPO, test and workspace path changes; it did not alter dataset records or initiate training.

## Current re-audit correction — 2026-12-20

- D01 and D02 below describe NewsSumm's lack of event clusters and its historical
  overlaps; they do not describe the separate prepared Multi-News files.
- The prepared Multi-News files pass structural and exact-overlap checks
  (41,417/5,240/5,262 rows), but the upstream source files are unavailable for
  independent provenance verification.
- The current full test suite is 62 passed, 0 failed. No production training,
  full-test predictions, baseline comparison, or ablation was run.

| ID | Priority | Issue / evidence | Recommended correction | Dependencies / completion criterion |
|---|---|---|---|---|
| D01 | P0 | NewsSumm JSONL has 0 verified MDS rows; every train/validation example is single-document. Its historical test gate confirms 34,553 rows, mean 1.0 document and 0 verified clusters. | Use only a dataset with event-level membership and cluster-aligned references; independently verify prepared Multi-News provenance before fitting. | Source files available; document verified cluster counts and holdout-safe split manifests |
| D02 | P0 | **CONFIRMED FOR HISTORICAL NEWSUMM SPLITS.** The NewsSumm scan found normalized cross-split overlap keys: 13 train/test, 2 validation/test, 8 train/validation. Current prepared Multi-News exact overlap is zero. | Keep dataset-specific split audits distinct; run exact and near-duplicate leakage checks before metric claims. | No group crosses splits; publish reproducible audit |
| D03 | P1 | `train_marl.py` requires external factory; trainer is generic and is not wired to A1/A2/A3. A3 weights are not optimized by discrete trainer. | Implement explicit state/action/reward adapters and joint/cooperative training, or narrow claims to heuristic pipeline. | Design decision; synthetic interface tests plus data-backed training episode |
| D04 | P1 | **RESOLVED 2026-12-08.** `sequence_ppo_loss` now uses current-minus-reference sampled token log probability and masks padding; regression tests cover sign/gradient and padding. | Keep the estimator documented as a finite-sample KL estimate, not exact distributional KL. | `tests/test_ppo.py`; focused and full tests pass |
| D05 | P1 | No factuality evaluator in default rewards; `CombinedReward` requires all channels, while orchestrator diagnostics do not feed training. | Choose and validate factuality method; normalize channels and wire measured objective into trainer. | Reference/evidence alignment; calibration and human validation |
| D06 | P1 | No model checkpoint, MDS prediction, baseline score, ablation or statistical result. | Complete only after D01-D05; lock test data and run comparable pre-registered experiments. | All data/model prerequisites; reproduce tables from saved predictions |
| D07 | P2 | **RESOLVED 2026-12-08.** Fallback test now injects a deterministic backend-unavailable stub. | Keep model-dependent inference out of unit-test setup. | Historical suite passed 55/55; current suite passes 62/62 |
| D08 | P2 | `run_evaluation.py` prose hard-codes absent PyTorch/Transformers and `validate_checkpoint` always returns blocked without trying load, although current runtime has both packages. | Derive report wording from runtime and distinguish "not loaded/not evaluated" from "dependency absent". | Test report under installed/absent runtime |
| D09 | P2 | A1 uses hashing and approximate regex token counts; A2 surface rules and A3 lexical attribution do not establish semantic relevance/factuality. | Validate tokenizer budgets, encoder quality and attribution against annotated samples; label proxies accurately. | External labels/evaluation |
| D10 | P2 | Dataset has 1,849 rows with replacement chars; at least one pilot output preserves corrupted characters. | Document normalization policy, report replacements, avoid silent source mutation; assess impact. | Dataset-specific preprocessing test |
| D11 | P2 | Literature registry is empty/unreviewed; novelty and citations are not verified. | Verify primary sources and compare contributions with prior MDS/RL work. | Research review with source records |
| D12 | P3 | Old reports assert runtime without Torch/Transformers, stale as of this audit. | Record environment timestamps and regenerate reproducibility docs on the target machine. | Update report-generation source, not historical evidence |
| D13 | P3 | No installed PDF report generator; no final audit PDF. | Use an approved local PDF converter and verify rendered pages. | Toolchain availability |

## Phased roadmap

A. **Critical data:** acquire verified MDS data; define event-level identity; deduplicate and produce group-disjoint train/validation/test.

B. **Model specification:** decide whether the contribution is a deterministic pipeline or actual MARL; specify measurable agent states, actions, transition, policy and shared/local reward.

C. **RL correctness/integration:** token-level KL sign is corrected; wire the generator and packing/aggregation actions to policy updates; prove gradients, parameter changes, checkpoint resume and deterministic replay on synthetic data.

D. **Data-backed training:** fit SFT and RL only after gates pass; log all configs, seeds, training curves, validation selection and checkpoints.

E. **Baselines:** execute six configured systems on the same held-out clusters, document adaptation/truncation, evaluate factuality and report failures.

F. **Ablations/statistics:** implement real component switches, retrain each, paired bootstrap/significance, and human evaluation.

G. **Scientific writing:** verify references and novelty, populate only measured tables/figures, update declarations, and validate PDF/LaTeX artifacts.

Minimal validation gate before any high-quality publication claim: D01/D02 resolved; real policy updates integrated; frozen checkpoints; all baseline and ablation predictions persisted; metrics/statistics reproducible; human factuality review completed.

The Pylance workspace import path was fixed in `.vscode/settings.json` with `MARL-MDS-Research/src` in `python.analysis.extraPaths`; the Pylance import scan then reported no unresolved modules. D08 and D12 remain open.
