# Evaluation protocol

## Completion gate

The benchmark runner does not execute inference merely because source text is
available. It requires a verified MDS test set, a loadable proposed checkpoint,
and a measured evaluation runtime. The current run is blocked by all of these
conditions.

NewsSumm test characteristics measured locally:

- 34,553 examples
- 1.0 document per example
- 343.065551 words per source on average
- 98.245681 words per reference on average
- single-document SDS classification

The runner found exact text/ID overlap counts of 13 between train/test, 2 between
validation/test, and 8 between train/validation. This additional contamination
finding precludes silently using the test split for final claims.

## Baselines

Baseline configurations are recorded in `configs/evaluation/baselines.yaml`.
Checkpoint loading and parameter counts are not asserted until the optional Torch/
Transformers stack is installed and an integrity probe succeeds. The exact named
checkpoints are candidates for validation, not successful local models.

## Metrics

ROUGE-1/2/L/Lsum, coverage proxies, compression, redundancy, repetition,
readability, and coherence are dependency-light implementations. ROUGE-Lsum is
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

The evaluation runner accepts `--train`, `--validation`, `--newsumm-test`, and
`--manifest` paths so its gate and overlap audit can be reproduced against
explicit split artifacts.

Paired bootstrap, paired permutation, Holm-Bonferroni correction, and paired
Cohen's dz are implemented for future measured pair arrays. No p-values or effect
sizes are reported until model predictions exist.

## Ablation and human evaluation

All ten requested ablation configurations are listed but remain not run. Running
an ablation that only removes output columns or substitutes a fallback is forbidden.
Human evaluation protocol and annotation template are in
`src/evaluation/human_evaluation/`; no human labels or agreement statistics exist.

## Chart and result rules

`src/evaluation/generate_charts.py` emits no chart for absent or blocked result
files. Predictions, metric arrays, confidence intervals, and significance outputs
must be persisted before a chart is generated.
