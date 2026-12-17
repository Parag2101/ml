# Statistical analysis

**Status:** blocked; no model predictions or paired metric arrays are available.

No bootstrap confidence intervals, permutation p-values, Holm-Bonferroni
corrected p-values, effect sizes, or significance claims are reported.

The implementation provides paired bootstrap and paired permutation functions,
plus paired Cohen's dz. It will require aligned prediction arrays for exactly
the same test examples from each model. The existing NewsSumm test set is not
a verified MDS test set and contains exact overlap with train/validation
examples, so it cannot supply a valid final paired benchmark.
