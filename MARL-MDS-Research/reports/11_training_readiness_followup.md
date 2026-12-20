# 11 - Training-readiness follow-up

## Current re-audit correction — 2026-12-20

The following measurements supersede this report's historical NewsSumm-only
training decision:

- The prepared Multi-News files contain 41,417 train, 5,240 validation and 5,262
  test rows. All train/validation records pass the structural MDS gate and exact
  train/validation, train/test and validation/test overlap counts are zero.
- The raw Multi-News upstream source files are absent, so split provenance cannot
  be independently verified and the split was not regenerated.
- Production SFT/RL training remains **NOT RUN**. Runtime is CPU-only
  (`torch 2.15.0+cpu`, CUDA unavailable); no trained checkpoint was created.
- Current `python -m pytest -q`: 62 passed, 0 failed. Gate and smoke artifacts:
  `reports/evidence/data_integrity_2026-12-20/`.

## Verified fixes

1. **Token-level PPO reference penalty:** changed `sequence_ppo_loss` from reference-minus-current log probability to current-minus-reference for the sampled-token KL(current || reference) estimate. Padding remains excluded. Added `tests/test_ppo.py` covering loss sign/gradient direction and masked padding.
2. **Fallback test determinism:** `test_extractive_fallback_generates_evidence_only_text` now injects an unavailable-backend stub, rather than relying on whether optional packages/model cache exist.
3. **Editor imports:** root `.vscode/settings.json` now adds `MARL-MDS-Research/src` to `python.analysis.extraPaths`. Pylance import scan reports no unresolved project imports; modified Python files report no errors.

## Historical verification — 2026-12-08

- Focused A3/PPO/training-gate tests: 14 passed in 7.31 s.
- Full test suite: 55 passed in 68.43 s.
- Synthetic PPO actor update: actor-head L1 delta 0.1599999; gradient norm 1.28175.
- Synthetic `MultiAgentTrainer`: 2 episodes ran, parameters changed, a 24,454-byte checkpoint was saved in a temporary directory, and resume continued at episode 3/global step 6. The temporary directory was automatically removed.
- One-row offline pretrained BART inference: 1 processed, 0 failures, total 46.149 s on CPU.

## Training decision

**Historical NewsSumm decision:** no full SFT or MARL training was started because
its splits are single-document, have no verified event clusters and had overlap
keys (13 train/test, 2 validation/test, 8 train/validation). This finding does not
describe the separate prepared Multi-News files.

There is no durable MARL/SFT checkpoint, training curve, or dataset-backed RL run.
The synthetic checkpoint was only a disposable smoke-test artifact. Next step is
to obtain the upstream Multi-News source files, regenerate to a fresh output
directory, and independently compare the manifest and row-level exclusion log
before any training. Exact current gate evidence is
`reports/evidence/data_integrity_2026-12-20/training_gate.json`.
