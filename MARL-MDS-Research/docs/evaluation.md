# Evaluation protocol

## Completion gate

The benchmark runner does not execute inference merely because source text is
available. It requires a verified MDS test set, a loadable proposed checkpoint,
and a measured evaluation runtime. The current run is blocked by all of these
conditions.

The canonical local evaluation split is `data/multinews/test.jsonl`, validated
against `data/multinews/dataset_manifest.json`. Its on-disk split counts are
41,417 train, 5,240 validation, and 5,262 test. A fresh exact-key/document-text
overlap scan found zero train/test, validation/test, and train/validation
overlaps. Reports claiming 5,594 test rows or overlap in these Multi-News files
refer to stale or different datasets and must not be combined with these results.

## Baselines

Baseline configurations are recorded in `configs/evaluation/baselines.yaml`.
The runner probes only local Hugging Face cache/checkpoint files by default; an
online load is explicit. Parameter counts are reported only after model weights
successfully load and are counted. The model IDs are candidates, not evidence of
task adaptation or successful benchmark inference.

## Metrics

ROUGE-1/2/L/Lsum, coverage proxies, compression, redundancy, and diversity are
dependency-light implementations. ROUGE-Lsum is
an internal sentence-level LCS-union implementation; it is not asserted to be
byte-for-byte equivalent to a particular external package. Coverage labels are
proxies: “entity” and “event” coverage are normalized lexical overlap;
“source diversity” counts documents with lexical representation rather than
newspaper metadata; numeric preservation is exact number-string overlap; and
readability is mean words per punctuation-delimited sentence. None of these
proxies establishes factuality or event annotation. BERTScore and embedding
similarity return unavailable rather than invented values when optional packages
and models are absent. Factuality requires independently installed and validated
QAFactEval, AlignScore, or compatible FactCC; no factuality score is inferred from
ROUGE or an LLM.

The evaluation runner accepts `--train`, `--validation`, `--test`, and
`--manifest` paths so its gate and overlap audit can be reproduced against
explicit split artifacts. The current report is isolated from the historical
pilot files under `reports/multinews/roadmap3_audit/`. Regenerate the active
Roadmap 4 gate with:

```powershell
python src/evaluation/run_evaluation.py `
  --train data/multinews/train.jsonl `
  --validation data/multinews/validation.jsonl `
  --test data/multinews/test.jsonl `
  --manifest data/multinews/dataset_manifest.json `
  --output-dir reports/roadmap4 `
  --tables-dir reports/roadmap4/tables
```

This checkout's upstream provenance, license, event-cluster, and cluster-gold
checks are unverified, so the current gate records all model runs as `Not Run`.
Historical BART output in `reports/multinews/predictions/` is pilot-only and is
not the current eligible benchmark. No full-test or comparative metrics are
claimed.

Paired bootstrap, paired permutation, Holm-Bonferroni correction, and paired
Cohen's dz are implemented for future measured pair arrays. No p-values or effect
sizes are reported until model predictions exist.

## Ablation and human evaluation

All eight A0-A7 configurations are listed but remain `Not Run`. The ablation
runner can consume saved per-configuration JSONL or CSV predictions and report
prediction-metric analysis separately. It keeps causal ablation status `Not Run`
without controlled retraining/checkpoint and run metadata; prediction files
alone do not prove which ablation was applied. Running
an ablation that only removes output columns or substitutes a fallback is forbidden.
Human evaluation protocol and annotation template are in
`src/evaluation/human_evaluation/`; no human labels or agreement statistics exist.

## Chart and result rules

`src/evaluation/generate_charts.py` emits no chart for absent or blocked result
files. Predictions, metric arrays, confidence intervals, and significance outputs
must be persisted before a chart is generated.
