# Abstract

This manuscript describes MARL-MDS, an integrated architecture for
multi-document abstractive summarization with a Hamilton Packing Agent,
a cross-document aggregation Agent and a Faithful Generator Agent.
The repository implements deterministic evidence packing, exact entity
alignment, cross-document attention, fallback generation, PPO/REINFORCE
actor-critic interfaces, reward components and data gates. NewsSumm is a
single-document dataset without verified event clusters. Separate prepared
Multi-News JSONL files contain 41,417 train, 5,240 validation and 5,262 test
rows and pass structural and exact-overlap checks; however, their upstream
source files are absent, so provenance was not independently reverified.
No production SFT/RL training or full-test comparison was run. One BART
test-example smoke prediction and ROUGE scores are saved, but are not a
benchmark. No claim of improved quality, factuality or efficiency is made.
The work is an architecture and integrity-gate prototype, not an
experimentally established MARL-MDS system.

**Keywords:** multi-document summarization; reinforcement learning;
multi-agent learning; factual consistency; evidence alignment;
abstractive summarization