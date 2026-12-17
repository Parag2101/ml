# 06 - Baseline comparison

**No comparative benchmark was run.** The current NewsSumm test split is blocked as MDS data, no proposed-model checkpoint exists, and the baseline configurations are not an executed evaluation suite.

| System | Configured checkpoint | Task note | Result |
|---|---|---|---|
| BART | `facebook/bart-large-cnn` | SDS checkpoint; no MDS fine-tuning | NOT RUN as benchmark |
| PEGASUS | `google/pegasus-xsum` | XSum adaptation not verified | BLOCKED |
| T5 | `google/flan-t5-base` | Adaptation required | BLOCKED |
| LED | `allenai/led-base-16384` | Long-context adaptation required | BLOCKED |
| PRIMERA | `allenai/PRIMERA-multinews` | MDS checkpoint; compatibility not verified | BLOCKED |
| BigBird-Pegasus | `google/bigbird-pegasus-large-arxiv` | ArXiv-domain checkpoint | BLOCKED |
| Proposed MARL-MDS | No trained checkpoint | No RL/SFT checkpoint; not scientifically evaluated | BLOCKED |

`baseline_results.csv` contains the exact required score columns with blank measured-score cells and explicit status/reason. No ROUGE, BERTScore, factuality, speed, memory, or throughput comparisons are claimed. A one-row BART pilot is not baseline evaluation and was not scored.

Required prerequisites: valid event clusters/references, group-disjoint splits, frozen configs and adapted checkpoints, same held-out examples, documented truncation, scorer versions, repeatable decode settings, and paired statistical analysis.
