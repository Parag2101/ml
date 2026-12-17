# Complete MARL-MDS project audit

## Executive decision

The repository is a testable research prototype with dataset acquisition,
inference interfaces, training gates, evaluation gates, and a manuscript
builder. It is **not yet an experimentally validated MARL-MDS system**.
NewsSumm has article-summary rows but no explicit event/cluster IDs; the
released split has one document per example. No MDS training was eligible,
no RL episodes were run, and there is no trained checkpoint or measured model
benchmark. The project lead should be notified that the requested MDS study is
blocked on verified event clusters and valid MDS data.

## Findings by workstream

1. **Dataset acquisition (Agent 1):** Zenodo version 1.0.0, CC BY 4.0, one
   XLSX file of 372,450,330 bytes. Local size and published MD5 match; workbook
   opened and yielded 348,766 data rows. Full observations are in
   [data_audit.md](../data_audit.md) and [integrity_report.md](../integrity_report.md).
2. **Inference (Agent 2):** A fresh one-row training-split pilot processed one
   example without error in 0.0256 seconds. It used the explicitly labeled
   `extractive_fallback_not_abstractive` path because Torch and Transformers
   are absent. This validates software wiring only, not abstractive generation,
   model quality, or MDS.
3. **Training (Agent 3):** The MDS eligibility gate admitted zero training and
   validation examples. It recorded zero epochs and episodes. The available
   SFT/RL implementations are unvalidated in this environment; no checkpoint
   was found. See [agent_3_audit.md](agent_3_audit.md).
4. **Evaluation (Agent 4):** The evaluation gate found 34,553 test rows, one
   document per example, one missing reference, and no verified clusters.
   Normalized overlap keys remain: 13 train/test, 2 validation/test,
   and 8 train/validation. These counts are intersecting ID/text-hash keys,
   not necessarily unique example pairs. Benchmark execution correctly remains
   blocked; these are not MDS scores.
5. **Publication (Agent 5):** The manuscript accurately withholds performance
   claims. The Markdown-to-LaTeX converter previously dropped tables and left
   citation keys unconverted; conversion now emits tables, citations, and
   math, and the DOCX builder emits tables. A TeX compiler is unavailable, so
   compilation is not verified. See [agent_5_audit.md](agent_5_audit.md).

## Repairs made during this audit

- Evaluation gates derive document counts from actual test records.
- Prediction recording applies limits to attempts, records failed examples,
  rejects empty predictions, and distinguishes unknown truncation from false.
- Split grouping normalizes Unicode compatibility forms, markup, case,
  whitespace, and missing scalar values before hashing.
- Contamination detection uses cleaned/case-folded text and excludes missing
  IDs and empty-text hashes.
- Evaluation split paths are configurable; GPU status is reported as
  unverified when its tooling is absent.
- Added and tested ROUGE-Lsum alongside ROUGE-1/2/L.
- Documented that lexical overlap metrics are proxies, not NER, event,
  factuality, newspaper-source, or standard readability measurements.
- Publication conversion preserves Markdown tables, citations, and math.

Existing split artifacts were not regenerated or overwritten. The worktree also
contains pre-existing unrelated untracked material; it was left untouched.

## Verification

See [testing_report.md](../testing_report.md). Focused and complete test suites
passed after repairs; compile checks passed. The evaluation runner generated a
blocked report and returned its expected non-zero status because prerequisites
are unmet.

## Recommendation

Do not proceed to model training or claim MDS performance. Obtain a licensed
dataset with explicit event-level document membership and aligned human
references, build group-disjoint splits, validate those labels, install a
supported model runtime, then run training and locked-test evaluation.
