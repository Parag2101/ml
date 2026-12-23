# Training eligibility gate

- **Status:** blocked
- **Mode:** multi-document summarization
- **Training started:** no
- **Training completed:** 0 epochs, 0 episodes (0%)
- **ML runtime:** torch installed: `True`, Transformers installed: `True`
- **GPU:** CUDA unavailable; CPU execution selected
- **Source provenance:** unverified (`data\multinews\dataset_manifest.json`)

## Split scans

| Mode | Split | Rows seen | Eligible rows | Exclusions |
|---|---|---:|---:|---|
| mds | train | 41417 | 41417 | `{}` |
| mds | validation | 5240 | 5240 | `{}` |
| single_document_sft | train | 41417 | 41417 | `{}` |
| single_document_sft | validation | 5240 | 5240 | `{}` |

Only records with at least two documents, an explicit cluster ID, and `cluster_ground_truth: true` are admitted. This scan does not infer clusters. Structural eligibility does not establish source provenance or gold-summary linkage.

## Provenance blockers

- Manifest has no checksummed source-file inventory.
- Upstream source files are unavailable.
- Upstream source-file hashes are not verified.
- Upstream dataset provenance is not verified.
- Dataset licensing is not verified for this use.
- Event-cluster structure is not verified.
- Cluster-level gold-summary linkage is not verified.
- One or more declared source files are unavailable.
- Declared source-file checksums do not all match.

## Split contamination

- **Gate:** eligible
- **Test split:** `data\multinews\test.jsonl`
- Train/test overlap: 0
- Validation/test overlap: 0
- Train/validation overlap: 0
- Contamination detected: `False`
