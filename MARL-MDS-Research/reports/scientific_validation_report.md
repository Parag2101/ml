# Scientific validation report

## What is verified

- The Zenodo workbook was downloaded, opened, and passed file size and MD5
  verification.
- The workbook contains 348,766 article-summary rows, with 348,760
  non-empty reference summaries.
- The released schema does not expose event/cluster identifiers.
- The generated NewsSumm test split has 34,553 single-document rows; 1
  reference is missing.
- Split overlap detected: 13 train/test, 2 validation/test, 8
  train/validation.
- A one-row train-only inference smoke test completed through an extractive
  fallback.

## What is not verified

- Genuine multi-document membership, cluster-to-reference alignment,
  cross-newspaper membership, temporal coherence, and within-cluster
  duplicates.
- Any abstractive model generation, trained MARL policy, baseline checkpoint,
  test-set prediction, ROUGE/semantic/factuality result, ablation, confidence
  interval, significance test, or human rating.
- CUDA/GPU hardware state and TeX compilation.

## Scientific decision

The data currently supports only single-document article-summary experiments,
subject to documented data quality and split leakage. It does not support a
gold-standard MDS evaluation. Do not treat generated similarity groups as
gold clusters. A valid MDS study requires an explicit cluster-annotated,
licensed corpus and references demonstrably aligned to each cluster.
