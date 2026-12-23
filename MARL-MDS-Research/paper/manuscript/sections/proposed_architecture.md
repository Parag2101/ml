## 3.2 MARL-MDS modules

## 3.2 MARL-MDS modules

### A1 Hamilton Packing

A1 segments sentences, estimates salience, filters redundancy and
applies a budget-aware greedy policy. The deterministic policy is in
`src/agents/hamilton_packing/selection_policy.py`.

### A2 Cross-Document Aggregation

A2 aligns normalized entity surface forms, preserves publication-date
features and computes cross-document attention. Numeric disagreements
and different dates are retained as unresolved candidates.

### A3 Faithful Generator

A3 optionally loads an encoder-decoder checkpoint and generates a
summary. If no model runtime is available, it uses an explicitly labeled
extractive fallback. The pilot output is not RL training or abstractive
model performance.

These figures illustrate the intended software flow; they are not empirical
results.

![Figure 1. Overall MARL-MDS architecture (design illustration)](../figures/figure_1_overall_architecture.png)
![Figure 2. Agent communication (design illustration)](../figures/figure_2_agent_communication.png)
![Figure 3. Hamilton packing (design illustration)](../figures/figure_3_hamilton_packing.png)
![Figure 4. Cross-document aggregation (design illustration)](../figures/figure_4_cross_document_aggregation.png)
![Figure 5. Faithful generator (design illustration)](../figures/figure_5_faithful_generator.png)
![Figure 6. RL workflow (design illustration)](../figures/figure_6_rl_workflow.png)
![Figure 7. Reward architecture (design illustration)](../figures/figure_7_reward_architecture.png)
![Figure 8. End-to-end pipeline (design illustration)](../figures/figure_8_end_to_end_pipeline.png)