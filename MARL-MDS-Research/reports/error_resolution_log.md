# Audit repairs and remaining issues

## Repairs applied

| Issue | Repair | Verification |
|---|---|---|
| Evaluation gate assumed a fixed one-document row | Count actual documents from test JSONL and report average | Evaluation gate rerun |
| Recorder limit was tied to successful rows; failures were omitted | Limit attempts, persist failure rows, reject empty predictions | Focused evaluation tests |
| Missing truncation metadata was reported as not truncated | Track known and unknown truncation separately | Focused evaluation tests |
| Empty IDs/text could create false contamination matches | Ignore missing IDs and empty normalized text hashes | Contamination report regenerated |
| Split grouping used raw text hashes | Normalize NFKC, markup, case, whitespace, and missing values | Focused split-key tests |
| Evaluation used hard-coded train/validation locations | Added CLI paths for both inputs | CLI help and gate run |
| GPU absence was asserted from unavailable tools | Report GPU as unverified when Torch and `nvidia-smi` are unavailable | Evaluation report regenerated |
| ROUGE-Lsum absent | Implemented summary-level LCS union score | Metric tests |
| Coverage/readability names implied stronger validity than implemented | Added definitions and limitations to metric docstrings | Source review and tests |
| Publication builder dropped tables and left citation keys raw | Preserve tables/math and convert citation keys in LaTeX; render DOCX tables | Publication tests and regenerated artifacts |

## Remaining blockers

- No verified event clusters or cluster-aligned references in NewsSumm.
- Existing split artifacts have exact normalized overlap and were not regenerated.
- No trained checkpoint, Torch/Transformers runtime, or verified GPU.
- No external dataset splits or factuality evaluator.
- No final test predictions or model metrics; all results/ablations/significance
  remain blocked.
- TeX compilation and visual review of DOCX are unavailable.
