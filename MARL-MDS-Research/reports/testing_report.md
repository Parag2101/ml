# Project audit testing report

## Results

- Focused audit/evaluation tests: **12 passed**.
- Final complete suite: **53 passed**.
- Publication conversion tests: **6 passed** after regeneration.
- Final Python compile check: `python -m compileall -q src tests` succeeded.
- `git diff --check` succeeded at the time checked.
- Evaluation gate ran against current splits and emitted a blocked report.
  Its non-zero exit status is expected because the benchmark prerequisites fail.

## Gate evidence

The gate observed 34,553 test examples, mean one document per example, one
missing reference, and zero verified MDS clusters. It found 13 train/test,
2 validation/test, and 8 train/validation intersecting ID/text-hash keys.
These counts do not necessarily equal unique example-pair counts. No benchmark
predictions or scores were measured.

## Reproducible commands

From the repository root:

```powershell
python -m pytest
python -m compileall -q src tests
python src\evaluation\run_evaluation.py
```

The evaluation command is expected to return a blocked status until data,
checkpoint, and runtime prerequisites are provided.
