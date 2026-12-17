# Model interfaces and limits

## Input schema (Agent 1 JSONL)

```json
{
  "example_id": "string",
  "cluster_id": null,
  "documents": [
    {
      "document_id": "string",
      "source": "string or null",
      "date": "string or null",
      "headline": "string or null",
      "text": "article body"
    }
  ],
  "reference_summary": "string or null",
  "split": "train",
  "cluster_ground_truth": false
}
```

Agent 1's existing export has the first six schema fields and `cluster_id: null`.
The validator accepts `cluster_ground_truth` as an explicit optional flag; absent
means false. The reference summary is used only by reward/evaluation interfaces, not
passed into the generator.

## Output

Each run serializes:

- `packed_evidence`: selected text, original IDs, source, date, salience, per-sentence
  token counts, budget and coverage estimate.
- `aggregation`: fused vectors, aligned entity mentions, numerical/date facts,
  chronology, attention weights, unresolved conflict candidates and provenance.
- `generation`: summary, generation mode, candidate sentence attributions, and
  unattributed claims.
- `reward_components`: float in the component's documented range or `null` when an
  external scorer/reference is unavailable.
- `timings`: measured per-stage elapsed seconds for the local run.
- `rl_trained: false`.

## Reward component ranges

| Component | Output | Range | Limitation |
|---|---:|---:|---|
| ROUGE-L | F1 | [0,1] or null | Token-LCS implementation; requires a reference |
| BERTScore | F1 | [0,1] or null | Optional package/model; requires a reference |
| Factual consistency | scorer output | [0,1] or null | Explicit scorer injection required |
| Information coverage | fraction of evidence sentences with token overlap | [0,1] | Lexical proxy, not semantic entailment |
| Redundancy penalty | repeated-token fraction | [0,1] | Larger is worse |
| Length penalty | normalized word-count deviation | [0,1] | Target/tolerance configured |

`ScaleNormalizer` maps declared raw ranges to [0,1]. It clips values; component
weights and the direction/sign convention remain the policy trainer's responsibility.

## Runtime measurement

`hardware_info()` reports CPU/CUDA availability when PyTorch is installed.
`TransformersSummarizerBackbone.diagnostics()` measures parameter count and reports
device/max input size. The CLI records stage latency. GPU allocation is not reported
unless measured on an installed CUDA runtime; no such runtime was available in the
implementation environment.
