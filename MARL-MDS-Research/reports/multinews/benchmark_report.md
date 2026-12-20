# Benchmark evaluation report

**Status:** partial

## Execution decision

A bounded smoke benchmark ran; this is not a full-test result.

- MARL-MDS has no trained checkpoint.
- Multi-News structural/exact-overlap gate: `eligible`; the upstream source files
  are absent locally, so source provenance was not independently reverified.
- Locally loadable baseline checkpoints: 1/6.
- Torch: `True`; Transformers: `True`.
- Execution device: `cpu`; GPU: `unavailable`.
- Contamination detected: `False`.

## Measured baseline results

| Model | Status | N | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Truncated inputs |
|---|---|---:|---:|---:|---:|---:|
| BART | measured | 1 | 0.2315112540192926 | 0.05825242718446602 | 0.1157556270096463 | 1 |
| PEGASUS | skipped | 0 |  |  |  |  |
| T5 | skipped | 0 |  |  |  |  |
| LED | skipped | 0 |  |  |  |  |
| PRIMERA | skipped | 0 |  |  |  |  |
| BigBird-Pegasus | skipped | 0 |  |  |  |  |
| MARL-MDS | skipped | 0 |  |  |  |  |

Unavailable checkpoints and failed models retain explicit reasons in `benchmark_report.json`; MARL-MDS and ablations remain unmeasured.

## Dataset characteristics

- Test examples: 5262
- Average documents per example: 2.686051
- Average source length: 1860.320981
- Average reference length: 227.598062
- Classification: MDS

## Split contamination

- Train/test overlap: 0
- Validation/test overlap: 0
- Train/validation overlap: 0
- Counts are intersecting ID/text-hash keys, not necessarily unique example pairs.
- Contamination detected: False

## Scientific integrity

The measured smoke metrics cover only the bounded examples and must not be presented as full test-set or thesis benchmark results.
