# 05 - Functionality and test results

## Current re-audit — 2026-12-20

- `python -m pytest -q`: **62 passed, 0 failed**.
- Multi-News structural gate passed with 41,417 train, 5,240 validation and 5,262
  test examples; exact split overlap was zero.
- Deterministic CPU smoke passed; it did not train production SFT/MARL or produce
  benchmark results.
- Upstream Multi-News source files are absent, so source provenance remains
  unverified. Full-test predictions, baseline comparisons and ablations were not
  run.
- Current evidence: `reports/evidence/data_integrity_2026-12-20/`.

## Executed commands

- Initial `python -m pytest -q` before fixes: **52 passed, 1 failed**, 125.14 s.
- Historical `python -m pytest -q` after 2026-12-08 fixes: **55 passed**, 68.43 s.
- Focused `tests/test_agent_a3.py tests/test_ppo.py tests/test_training_pipeline.py -q`: **14 passed**, 7.31 s.
- Offline CPU pilot with the default config on `data/splits/train.jsonl`, `--limit 1`, writing to a new audit evidence path: **1 processed, 0 failures**.
- Read-only MDS eligibility scan of all train/validation rows and test gate.
- Synthetic CPU PPO actor update (no project dataset or saved checkpoint).

Machine-readable results: `reports/test_results.json`. Pipeline log, output and manifest: `reports/evidence/pilot/`.

## Initially failing test (fixed)

`tests/test_agent_a3.py::test_extractive_fallback_generates_evidence_only_text` expected an exact extractive fallback. In this environment both torch and Transformers are installed and `facebook/bart-large-cnn` is locally available, so `FaithfulGeneratorAgent(backbone=None)` loaded BART. The test now injects a deterministic backend-unavailable stub. The final full suite passes.

The same model load emitted Transformers warnings about `forced_bos_token_id` and simultaneous `max_length`/`max_new_tokens` (and `min_length`/`min_new_tokens`) configuration.

## End-to-end pilot

Run used default `configs/model.yaml`, `data/splits/train.jsonl`, limit 1, seed 13, hashing sentence encoder (384 dimensions), A1 budget 768, BART `facebook/bart-large-cnn`, max input 1024, output max/min 160/30, 4 beams, deterministic decoding, CPU. `HF_HUB_OFFLINE=1` was set, so this exercised local model files only.

| Stage | Result |
|---|---:|
| A1 candidates / selected / approximate tokens | 8 / 8 / 204 of 768 |
| A1 time | 0.00292 s |
| A2 documents / evidence / conflict candidates | 1 / 8 / 0 |
| A2 time | 0.01593 s |
| A3 | `pretrained_abstractive`, BART loaded; 38-word summary |
| A3 time / total | 46.12793 s / 46.14911 s |
| Failed examples | 0 |
| `rl_trained` / verified MDS gold | false / false |

Output is in `reports/evidence/pilot/generations.jsonl`. It demonstrates an SDS CPU inference path only, not multi-document quality, training, or factuality. Its summary includes U+FFFD replacement characters, consistent with known source corruption.

## Focused coverage and limitations

Passing tests cover A1 budget/provenance and invalid/empty input; A2 cross-document masks, conflict candidates, temporal labels and provenance; A3 error surfacing/attribution/injected adapter; schema, reward/evaluation gates, training eligibility, sequence PPO KL sign/padding, and publication artifacts. A separate synthetic trainer smoke test verified an update, checkpoint save and resume. No repository test or smoke test establishes valid data-backed MARL training, six baseline inference, or empirical ablation.

No existing checkpoints or outputs were overwritten. The full suite and synthetic trainer outputs are summarized in `reports/test_results.json`; the test record is `reports/execution_logs/pytest_20261208.md`.
