# Audit reproducibility report

## Dataset evidence

- Source: Zenodo record 17670865, version 1.0.0, CC BY 4.0.
- Downloaded file: `NewsSumm Dataset.xlsx`; 372,450,330 bytes.
- Zenodo MD5 and local MD5 match: `1b55e77a5e22a1d82d744a71dcf86fc3`.
- Dataset processing generated 348,766 workbook rows. No published row-count
  baseline was available.
- The raw source is preserved; no workbook extraction or edits were made.

## Runtime and execution

- Python: 3.12.10.
- PyTorch: unavailable.
- Transformers: unavailable.
- `nvidia-smi`: unavailable; GPU status is unverified.
- One-row training-split pilot: 1 processed, 0 failures, about 0.0256 seconds;
  mode `extractive_fallback_not_abstractive`.
- MDS SFT/RL: not started; zero MDS-eligible rows and no checkpoint.
- Benchmark: not started; gate produced blocked status.

## Re-run

Run the test and audit commands in `README.md`. `src\evaluation\run_evaluation.py`
accepts explicit `--train`, `--validation`, `--newsumm-test`, and `--manifest`
paths. It writes report and table outputs and returns a blocked status when
scientific prerequisites are absent.

Existing split artifacts were not overwritten during this audit. Preserve the
reported overlap counts and create a separately versioned, reviewed split
before any future experiment.
