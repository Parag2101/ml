# 06 - Baseline comparison

**No comparative benchmark was run.** The NewsSumm test split is single-document and unsuitable for MDS; the prepared Multi-News split passes structural and exact-overlap gates, but upstream provenance has not been independently reverified. No proposed-model checkpoint exists, and the baseline configurations are not an executed full-test evaluation suite.

| System | Configured checkpoint | Task note | Result |
|---|---|---|---|
| BART | `facebook/bart-large-cnn` | SDS checkpoint; no MDS fine-tuning | NOT RUN as benchmark |
| PEGASUS | `google/pegasus-xsum` | XSum adaptation not verified | NOT RUN |
| T5 | `google/flan-t5-base` | Adaptation required | NOT RUN |
| LED | `allenai/led-base-16384` | Long-context adaptation required | NOT RUN |
| PRIMERA | `allenai/PRIMERA-multinews` | MDS checkpoint; compatibility not verified | NOT RUN |
| BigBird-Pegasus | `google/bigbird-pegasus-large-arxiv` | ArXiv-domain checkpoint | NOT RUN |
| Proposed MARL-MDS | No trained checkpoint | No RL/SFT checkpoint; not scientifically evaluated | NOT RUN |

`baseline_results.csv` contains blank full-test score cells with explicit `NOT RUN` status/reasons. The one-example BART smoke has a measured ROUGE score in `reports/multinews/benchmark_report.json`; it is not a comparative benchmark and is not copied into the full-test table. No BERTScore, factuality, speed, memory, or throughput comparison is claimed.

Required prerequisites: valid event clusters/references, group-disjoint splits, frozen configs and adapted checkpoints, same held-out examples, documented truncation, scorer versions, repeatable decode settings, and paired statistical analysis.
