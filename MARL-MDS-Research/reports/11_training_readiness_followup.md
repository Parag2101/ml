# 11 - Training-readiness follow-up

## Verified fixes

1. **Token-level PPO reference penalty:** changed `sequence_ppo_loss` from reference-minus-current log probability to current-minus-reference for the sampled-token KL(current || reference) estimate. Padding remains excluded. Added `tests/test_ppo.py` covering loss sign/gradient direction and masked padding.
2. **Fallback test determinism:** `test_extractive_fallback_generates_evidence_only_text` now injects an unavailable-backend stub, rather than relying on whether optional packages/model cache exist.
3. **Editor imports:** root `.vscode/settings.json` now adds `MARL-MDS-Research/src` to `python.analysis.extraPaths`. Pylance import scan reports no unresolved project imports; modified Python files report no errors.

## Verification

- Focused A3/PPO/training-gate tests: 14 passed in 7.31 s.
- Full test suite: 55 passed in 68.43 s.
- Synthetic PPO actor update: actor-head L1 delta 0.1599999; gradient norm 1.28175.
- Synthetic `MultiAgentTrainer`: 2 episodes ran, parameters changed, a 24,454-byte checkpoint was saved in a temporary directory, and resume continued at episode 3/global step 6. The temporary directory was automatically removed.
- One-row offline pretrained BART inference: 1 processed, 0 failures, total 46.149 s on CPU.

## Training decision

**No full SFT or MARL training was started.** The current MDS gate independently scans 279,549 train and 34,664 validation records and admits zero examples; all records are single-document and do not have verified event clusters. Test has 34,553 examples with one document each, one missing reference, and the splits have confirmed overlap keys (13 train/test, 2 validation/test, 8 train/validation). Training on these data or bypassing the gate would misrepresent single-document article-summary task as MDS and invalidate held-out claims.

There is no durable MARL/SFT checkpoint, training curve, or dataset-backed RL run. The synthetic checkpoint was only a disposable smoke-test artifact. Next step is to obtain a licensed, verified event-cluster corpus and produce group-disjoint splits; only then should full training be attempted. Exact verification records: `reports/test_results.json`, `reports/evidence/mds_data_gate.json`, and `reports/evidence/contamination_scan.json`.
