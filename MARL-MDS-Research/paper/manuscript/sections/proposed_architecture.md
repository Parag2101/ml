# 4. Proposed MARL-MDS Architecture

## 4.1 A1 Hamilton Packing

A1 segments sentences, estimates salience, filters redundancy and
applies a budget-aware greedy policy. The deterministic policy is in
`src/agents/hamilton_packing/selection_policy.py`.

## 4.2 A2 Cross-Document Aggregation

A2 aligns normalized entity surface forms, preserves publication-date
features and computes cross-document attention. Numeric disagreements
and different dates are retained as unresolved candidates.

## 4.3 A3 Faithful Generator

A3 optionally loads an encoder-decoder checkpoint and generates a
summary. If no model runtime is available, it uses an explicitly labeled
extractive fallback. The pilot output is not RL training or abstractive
model performance.