# 04 - NewsSumm dataset audit

## Source and observed release

The local source workbook is the single Zenodo 17670865 XLSX (372,450,330 bytes); the checked-in `reports/data_audit.json` records version 1.0.0, CC BY 4.0, 348,766 rows, and matches the dataset acquisition/integrity reports. Source fields are article text, human summary, newspaper, date, headline and category. `event_identifier_columns` and `cluster_identifier_columns` are empty; verified clusters: 0.

| Statistic | Recorded value |
|---|---:|
| Rows | 348,766 |
| Non-empty article bodies | 348,749 |
| Non-empty reference summaries | 348,760 |
| Missing article bodies / summaries | 17 / 6 |
| Invalid rows | 3,234 |
| Exact duplicate article excess rows | 40,190 (23,168 distinct repeated texts) |
| Exact duplicate summary excess rows | 23,512 (11,749 distinct repeated summaries) |
| Mean / median article words | 343.26 / 281 |
| Mean / median reference words | 97.81 / 95 |
| Article / summary maximum words | 5,513 / 5,191 |
| Missing or unparseable dates | 1,352 |
| Future-year records beyond 2026 audit cutoff | 17 |
| Rows with U+FFFD replacement character | 1,849 |

Duplicate counts are exact normalized-text hashes; no near-duplicate claim is made. Source/category cardinalities are raw observed values (3,721 / 5,074), not validated ontologies.

## Split audit (independently scanned)

| Split | Rows seen | MDS-eligible | Exclusions |
|---|---:|---:|---|
| Train | 279,549 | 0 | 279,529 single-document; 17 invalid document; 3 missing reference |
| Validation | 34,664 | 0 | 34,664 single-document |
| Test | 34,553 | blocked | mean 1.0 document/example; 1 missing reference; 0 verified clusters |

Manifest indicates 80/10/10 deterministic split over article text hashes, but this is not event/cluster-disjoint splitting. An independent full rescan reproduced 13 train-test, 2 validation-test and 8 train-validation intersecting normalized keys. These are intersecting ID/text-hash keys, not necessarily unique example pairs. This confirms contamination in the prepared splits.

## Suitability and recommendation

As released and serialized here, this is article-summary (SDS) material. It lacks validated multi-document event groups and one cluster-aligned reference per group. Do not construct artificial event clusters or treat article summaries as cluster references. The training gate correctly refuses MDS training; the test gate correctly blocks MDS evaluation. A verified event-cluster corpus with cluster-aligned human summaries and group-disjoint splits is a prerequisite to the proposed research.

Source evidence: `reports/data_audit.json`, `reports/data_audit.md`, `reports/cluster_validation.md`, `data/splits/dataset_manifest.json`, `src/training/jsonl_dataset.py`, `src/evaluation/inference.py`, and a fresh `evaluation.contamination.contamination` scan across all three JSONL files. The original workbook statistics were taken from the existing machine-readable audit; the eligibility/test-gate and contamination scans were freshly run against the JSONL splits.
