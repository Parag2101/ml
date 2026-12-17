# Agent 4 audit: evaluation and metrics

**Status: gates and reporting run; benchmark intentionally blocked.**

The regenerated gate reports 34,553 NewsSumm test examples, average one
document per example, zero verified cluster labels, and one missing reference.
It appropriately reports `benchmark_executed: false` and
`results_measured: false`. Text-overlap checks found 13 train/test, 2
validation/test, and 8 train/validation intersecting ID/text-hash keys after
normalization; these are not necessarily unique example-pair counts.

Metric limitations:

- ROUGE measures lexical overlap; ROUGE-Lsum is now also implemented and
  covered by tests, but no model predictions were scored.
- Entity, event, and key-fact coverage functions are lexical proxies, not
  structured entity/event annotation.
- “Source diversity” measures lexical representation of document text, not
  newspaper metadata diversity.
- Numeric preservation uses exact number-string overlap, not factual
  validation.
- Readability is average words per punctuation-delimited sentence, not a
  standard readability index.
- BERTScore/factuality models and baseline checkpoints were unavailable.

No baseline, proposed model, ablation, significance result, or test prediction
was generated.
