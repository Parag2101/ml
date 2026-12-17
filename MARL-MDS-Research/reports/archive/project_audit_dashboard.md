# MARL-MDS project audit dashboard

| Area | Status | Evidence / next action |
|---|---|---|
| NewsSumm acquisition and integrity | Verified | `reports/integrity_report.md`; one 372,450,330-byte XLSX, Zenodo MD5 and local file size match |
| Dataset schema and statistics | Audited | `reports/data_audit.md`; 348,766 article-summary rows; no event or cluster IDs |
| Genuine MDS eligibility | **Blocked** | `reports/cluster_validation.md`; zero verified clusters. Project lead should be notified before any MDS experiment |
| Agent 2 inference | Interface smoke-tested only | One training example processed via `extractive_fallback_not_abstractive`; no pretrained generation |
| Agent 3 SFT/RL | **Blocked / untrained** | MDS eligibility scan admitted zero examples; no trained checkpoint; Torch/Transformers unavailable |
| Agent 4 benchmark | **Blocked** | Test set is single-document, overlaps other splits, and has one missing reference; no model scores measured |
| Manuscript package | Evidence-based draft | Table and citation rendering repaired; LaTeX compiler and human evaluation remain unavailable |
| Tests | Passing | Full suite result recorded in `reports/testing_report.md` |
| End-to-end MDS result | **Not produced** | Dataset clusters, eligible MDS training data, trained models, and valid MDS test data are absent |

## Required project decision

NewsSumm version 1.0.0 does not supply explicit document/event clusters. Do not
describe training, testing, or benchmark results as multi-document summarization.
Acquire a separately licensed and properly clustered MDS dataset, then create
deduplicated group-based splits and re-run all gates before training.

See [complete_project_audit.md](complete_project_audit.md) and
[final_project_status.md](final_project_status.md) for the consolidated findings.
