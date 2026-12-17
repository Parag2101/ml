# Training eligibility gate

- **Status:** eligible
- **Mode:** multi-document summarization
- **Training started:** no
- **Training completed:** 0 epochs, 0 episodes (0%)
- **ML runtime:** torch installed: `True`, Transformers installed: `True`
- **GPU:** not verified; no torch runtime probe was run

## Split scans

| Mode | Split | Rows seen | Eligible rows | Exclusions |
|---|---|---:|---:|---|
| mds | train | 41417 | 41417 | `{}` |
| mds | validation | 5240 | 5240 | `{}` |
| single_document_sft | train | 41417 | 41417 | `{}` |
| single_document_sft | validation | 5240 | 5240 | `{}` |

Only records with at least two documents, an explicit cluster ID, and `cluster_ground_truth: true` are admitted. This scan does not infer clusters.
