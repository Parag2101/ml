# Cross-agent integration audit

The five workstreams compose safely in their current blocked state:

1. Agent 1 supplies the source workbook and integrity/schema evidence.
2. Agent 2 can parse single-document rows, but its tested output used an
   extractive fallback and cannot establish MDS behavior.
3. Agent 3's verified-cluster schema gate rejects NewsSumm for MDS before
   model loading; it records no training.
4. Agent 4 independently verifies the test split is single-document, detects
   split overlap, and refuses to publish benchmark results.
5. Agent 5 derives manuscript status from measured evidence and states the
   blockers rather than filling missing results.

The main data contract mismatch is fundamental: the project is named and
designed for MDS, but the acquired source and generated fallback splits contain
article-summary pairs without gold event groupings. Individual per-row
summaries do not prove that multiple articles share an event or that a
reference summarizes a cluster.

The dataset splitter now normalizes article text before producing group keys.
Existing train/validation/test artifacts were deliberately preserved; their
measured overlap remains a blocker. A corrected split must be regenerated to a
new version only after source-data quality decisions are reviewed, then its
manifest and checksums must be recorded before any training or test run.

No currently verified dependency path leads to an end-to-end MDS result:
clustered data, eligible MDS rows, trained checkpoints, and a valid
cluster-level test set are all missing.
