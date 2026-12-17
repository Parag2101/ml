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

# 1. Introduction

## 1.1 Background

Automatic summarization condenses source information while preserving
content and readability. Multi-document summarization adds the need to
select evidence across articles, reconcile shared and conflicting claims,
retain provenance and produce a coherent abstractive summary.

## 1.2 Evidence from this repository

NewsSumm is suitable for article-summary experimentation only as released.
It contains no verified event identifiers or cluster-level reference
summaries. This distinction prevents the repository from manufacturing an
MDS benchmark.

## 1.3 Research objectives

The architecture was implemented as an explicit sequential pipeline.
It is designed to permit future verified MDS training, not to claim that
training or evaluation has occurred. The research objective is to provide
a scientifically bounded framework for evidence selection, cross-document
fusion, faithful generation and cooperative policy optimization.

## 1.4 Contributions

The implemented contributions are:

1. a strict verified-cluster training gate;
2. deterministic, provenance-preserving A1 packing;
3. exact cross-document entity and temporal alignment;
4. optional generator fallback with explicit limitations;
5. PPO, GAE, REINFORCE, actor-critic, KL and checkpoint interfaces;
6. a missing-component reward policy that refuses fabricated scores;
7. a benchmark execution gate and split-contamination detector; and
8. reproducible evidence manifests, tables and human-evaluation protocol.

No experimental contribution is claimed because no training or model
comparison was executed.

# 2. Related Work

Encoder-decoder summarization systems provide important baselines. BART
uses denoising sequence-to-sequence pretraining [Lewis2020]; PEGASUS uses
gap-sentence generation [Zhang2020]; T5 formulates language tasks as text
generation [Raffel2020]. LED and BigBird address long-document context
through more efficient attention [Beltagy2020,Zaheer2020]. PRIMERA provides
multi-document pretraining by entity-based sentence masking [Xiao2022].
Multi-News is a verified multi-document dataset with explicit source groups
[Fabbri2019], unlike the released NewsSumm schema.

PPO is a clipped policy-gradient method for stable language or control
optimization [Schulman2017]. However, the repository implements PPO
interfaces only; it does not include a completed training run. The
contribution therefore is architectural and methodological rather than an
established empirical advance.

# 3. Problem Formulation

Let source cluster \(D=\{d_1,\ldots,d_m\}\), selected evidence
\(E\subseteq D\), and human reference \(S^*\). The architecture decomposes
the MDS task into:

\[
E=\pi_{A1}(D),\qquad Z=\pi_{A2}(E),\qquad
S\sim \pi_{A3}(\cdot\mid Z).
\]

For a sentence cost \(l_i\), remaining budget \(B\), salience score
\(q_i\), and source-diversity bonus \(\delta\), A1 greedily maximizes
the implemented utility

\[
i^*=\arg\max_{i:l_i\le B}
\frac{q_i+\delta\mathbf 1[u_i\text{ unseen}]}{l_i}.
\]

For normalized representations \(q_i,k_j\), cross-document attention is

\[
a_{ij}=\operatorname{softmax}_{j:d_i\ne d_j}
\left(\frac{\cos(q_i,k_j)}{T}\right),\qquad
h_i=\sum_j a_{ij}v_j.
\]

For implemented PPO, the clipped objective uses

\[
L^{CLIP}=\mathbb E_t[
-\min(r_t(\theta)A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)A_t)],
\]

with GAE

\[
A_t=\delta_t+(\gamma\lambda)A_{t+1},\qquad
\delta_t=r_t+\gamma V(s_{t+1})-V(s_t).
\]

These equations are implementation specifications, not evidence of a
trained model.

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

# 5. Reinforcement Learning Framework

The Agent 3 module implements PPO, REINFORCE, actor-critic, GAE,
discounted returns, action masking, checkpoint/RNG recovery and
shared/local reward mixing. The PPO configuration sets
`clip_epsilon=0.2`, `value_coefficient=0.5`,
`entropy_coefficient=0.01`, `kl_coefficient=0.02`, and
`max_gradient_norm=0.5`.

The reward interface defines weights of 0.30 ROUGE, 0.20 semantic,
0.25 factuality, 0.15 coverage, 0.05 redundancy and 0.05 length.
It refuses to compute a combined reward if a required component is missing.
Thus no weight combination is presented as an observed experimental result.

No RL checkpoint exists, no epoch or episode was completed, and the
training gate is blocked by zero verified MDS examples.

# 6. Experimental Setup

## 6.1 NewsSumm

Agent 1 found 348,766 workbook rows and no verified event clusters.
Agent 4 measured 34,553 test rows, one document per row, 343.065551
average source words and 98.245681 average reference words. Exact
train/test overlap is 13 and validation/test overlap is 2.

## 6.2 External datasets

CNN/DailyMail, Newsroom and Multi-News were not locally available as
verified official splits. Their status remains `not_accessed`.

## 6.3 Baselines

Candidate baselines are BART, PEGASUS, T5, LED, PRIMERA and
BigBird-Pegasus. Checkpoint names and context limits are recorded in
`outputs/tables/model_configurations.csv`, but parameter counts and loads
remain unverified.

## 6.4 Hardware

Python 3.12.10 was used. PyTorch and Transformers were not installed,
and no NVIDIA GPU was detected. No fair inference benchmark can be
claimed under these conditions.

# 7. Evaluation Metrics

ROUGE-n precision, recall and F1 and ROUGE-L are implemented over
case-folded word tokens. BERTScore and embedding similarity are optional
and remain unavailable without packages and model validation.
Factuality, entity, event, key-fact and numerical-fact coverage require
validated evaluator implementations. Coherence, redundancy, repetition,
compression ratio and readability are clearly defined proxies and are not
evidence of human judgment.

Statistical utilities implement paired percentile bootstrap, paired
permutation testing, Holm-Bonferroni correction and paired Cohen's dz.
No p-value or confidence interval is reported without aligned predictions.

# 8. Results

No model benchmark was executed. The reported results are therefore
dataset and infrastructure measurements only:

| Item | Measured result |
|---|---:|
| NewsSumm test examples | 34,553 |
| Documents per test example | 1.0 |
| Average source words | 343.065551 |
| Average reference words | 98.245681 |
| Train/test exact overlap | 13 |
| Validation/test exact overlap | 2 |
| Verified MDS clusters | 0 |
| Completed RL episodes | 0 |

No Main ROUGE, semantic, factuality, coverage, coherence, efficiency,
ablation or significance result should be inferred.

# 9. Ablation Study

Ablation configurations for A1, A2, A3, RL, factuality, coverage,
redundancy, KL and independent agents are specified, but no controlled
retraining was performed. The ablation report is blocked and contains
no performance values.

# 10. Statistical Analysis

Paired bootstrap, permutation, Holm-Bonferroni and paired Cohen's dz
implementations exist. They cannot be applied to a performance comparison
until every model produces predictions on exactly the same valid test
examples.

# 11. Qualitative Analysis

No model predictions are available. Qualitative examples would require
a valid MDS test cluster and seven measured summaries. The repository
does not fabricate examples or favorably selected cases.

# 12. Discussion

The strongest defensible result is that a mature-looking MDS pipeline
cannot be treated as experimentally established on NewsSumm. The
architecture separation of packing, aggregation and generation is
engineered and testable, but no cooperative-RL benefit was demonstrated.

The contamination detector also found exact overlap across split pairs.
Before future evaluation, split generation must be refreshed and
near-duplicate detection should be added.

# 13. Limitations

- The NewsSumm release lacks verified MDS clusters.
- Agent 3 has no trained checkpoint.
- PyTorch, Transformers and GPU tooling are unavailable.
- External datasets were not independently licensed or split-verified.
- Factuality evaluators are absent.
- The exact contamination detector reports normalized source-text and
  example-ID overlap but does not detect all semantic near-duplicates.
- Human evaluation remains pending.
- Baseline parameter counts and loadability were not verified.
- No claim of publication to a named journal can be made until journal
  author guidelines are selected.

# 14. Conclusion

MARL-MDS currently constitutes a reproducible architectural and
training-interface framework, not a validated multi-document
summarization model. Future work must begin with a verified MDS dataset,
train and checkpoint all components, validate all baselines in a common
environment, isolate held-out test data and run paired statistical
analysis before claiming experimental improvement.

# 15. Data and Code Availability

NewsSumm is sourced from Zenodo record 17670865, version 1.0.0,
under CC BY 4.0. The repository retains the original workbook unchanged.
Implementation and report paths are listed in the evidence manifest.
No trained model checkpoint is available.

# 16. Ethical Considerations

The project does not treat source provenance as a guaranteed factuality
guarantee. Summaries require source attribution, factual review and
responsible presentation. Dataset licensing and news-source rights must
be respected. Human annotation requires informed consent and safe data
handling if the protocol is conducted.

# 17. Declarations

Author affiliations, funding, conflicts of interest and individual
contributions were not supplied and are therefore not asserted.
Generative-AI assistance does not replace author responsibility for
scientific review.