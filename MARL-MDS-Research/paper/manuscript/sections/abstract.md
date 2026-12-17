# Abstract

This manuscript describes MARL-MDS, an integrated architecture for
multi-document abstractive summarization with a Hamilton Packing Agent,
a cross-document aggregation Agent and a Faithful Generator Agent.
The repository implements deterministic evidence packing, exact entity
alignment, cross-document attention, fallback generation, PPO/REINFORCE
actor-critic interfaces, reward components and strict data gates. The
released NewsSumm workbook contains article-summary pairs rather than
verified event clusters: the audit found 348,766 rows, no explicit cluster
field and zero verified multi-document clusters. Agent 3 therefore trained
no model, and Agent 4 could not execute the baseline or MARL-MDS benchmark.
The measured test fallback contains 34,553 rows, with one document per
example. Exact train/test overlap was 13 and validation/test overlap was
2. Consequently, no claim of improved ROUGE, factuality, coverage,
coherence or efficiency is made. The principal contribution of the present
work is a reproducible, evidence-preserving architecture and integrity gate,
not an experimentally established MARL-MDS performance advantage.

**Keywords:** multi-document summarization; reinforcement learning;
multi-agent learning; factual consistency; evidence alignment;
abstractive summarization