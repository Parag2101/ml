# Training eligibility gate

- **Status:** blocked
- **Mode:** multi-document summarization
- **Training started:** no
- **Training completed:** 0 epochs, 0 episodes (0%)
- **ML runtime:** torch installed: `True`, Transformers installed: `True`
- **GPU:** not verified; no torch runtime probe was run

## Split scans

| Mode | Split | Rows seen | Eligible rows | Exclusions |
|---|---|---:|---:|---|
| mds | train | 278543 | 0 | `{"invalid_document": 17, "missing_reference_summary": 3, "not_multi_document": 278523}` |
| mds | validation | 34542 | 0 | `{"not_multi_document": 34542}` |
| single_document_sft | train | 278543 | 278523 | `{"invalid_document": 17, "missing_reference_summary": 3}` |
| single_document_sft | validation | 34542 | 34542 | `{}` |

Only records with at least two documents, an explicit cluster ID, and `cluster_ground_truth: true` are admitted. This scan does not infer clusters.
