# 7. Evaluation Metrics

ROUGE-n precision, recall and F1 and ROUGE-L are implemented over
case-folded word tokens. BERTScore and embedding similarity are optional
and remain unavailable without packages and model validation.
Factuality, entity, event, key-fact and numerical-fact coverage require
validated evaluator implementations. Coherence, redundancy, repetition,
compression ratio and readability are clearly defined proxies and are not
evidence of human judgment.

Statistical utilities implement paired percentile bootstrap, paired
permutation testing, Holm-Bonferroni correction and paired Cohen's dz.
No p-value or confidence interval is reported without aligned predictions.