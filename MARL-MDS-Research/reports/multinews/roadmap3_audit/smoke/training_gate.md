# Training eligibility gate

- **Status:** eligible
- **Mode:** multi-document summarization
- **Training started:** no
- **Training completed:** 0 epochs, 0 episodes (0%)
- **ML runtime:** torch installed: `True`, Transformers installed: `True`
- **GPU:** CUDA unavailable; CPU execution selected
- **Source provenance:** verified (`C:\Users\HP\AppData\Local\Temp\marl-mds-smoke-fixture-7b1npx6g\dataset_manifest.json`)

## Split scans

| Mode | Split | Rows seen | Eligible rows | Exclusions |
|---|---|---:|---:|---|
| mds | train | 1 | 1 | `{}` |
| mds | validation | 1 | 1 | `{}` |
| single_document_sft | train | 1 | 1 | `{}` |
| single_document_sft | validation | 1 | 1 | `{}` |

Only records with at least two documents, an explicit cluster ID, and `cluster_ground_truth: true` are admitted. This scan does not infer clusters. Structural eligibility does not establish source provenance or gold-summary linkage.

## Split contamination

- **Gate:** eligible
- **Test split:** `C:\Users\HP\AppData\Local\Temp\marl-mds-smoke-fixture-7b1npx6g\test.jsonl`
- Train/test overlap: 0
- Validation/test overlap: 0
- Train/validation overlap: 0
- Contamination detected: `False`
