# 1. Introduction

## 1.1 Background

Automatic summarization condenses source information while preserving
content and readability. Multi-document summarization adds the need to
select evidence across articles, reconcile shared and conflicting claims,
retain provenance and produce a coherent abstractive summary.

## 1.2 Evidence from this repository

NewsSumm is suitable for article-summary experimentation only as released.
It contains no verified event identifiers or cluster-level reference
summaries. Separate prepared Multi-News JSONL files are present and pass
the local multi-document schema and exact-overlap gates, but the upstream
source files are absent, so their provenance was not independently
reverified. Neither dataset status is treated as evidence of trained-model
quality.

## 1.3 Research objectives

The architecture was implemented as an explicit sequential pipeline.
It is designed to permit future verified MDS training, not to claim that
training or evaluation has occurred. The research objective is to provide
a scientifically bounded framework for evidence selection, cross-document
fusion, faithful generation and cooperative policy optimization.

## 1.4 Contributions

The implemented contributions are:

1. a structural multi-document eligibility and split-contamination gate;
2. deterministic, provenance-preserving A1 packing;
3. exact cross-document entity and temporal alignment;
4. optional generator fallback with explicit limitations;
5. PPO, GAE, REINFORCE, actor-critic, KL and checkpoint interfaces;
6. a missing-component reward policy that refuses fabricated scores;
7. a benchmark execution gate and split-contamination detector; and
8. reproducible evidence manifests, tables and human-evaluation protocol.

No experimental contribution is claimed because no training or model
comparison was executed.