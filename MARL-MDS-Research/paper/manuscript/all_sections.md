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
training gate has not led to training. Prepared Multi-News data passes
structural checks, but source provenance is not independently verified.

# 6. Experimental Setup

## 6.1 NewsSumm

The workbook contains 348,766 rows and has no verified event clusters.
Its records are single-document and are not used as MDS data.

## 6.2 Prepared Multi-News files

The checked-in prepared files contain 41,417 train, 5,240 validation and
5,262 test rows. All train and validation rows pass the MDS schema gate;
the exact train/validation, train/test and validation/test overlap counts
are zero. The manifest identifies Hugging Face `alexfabbri/multi_news` as
the source, but the upstream files needed to reproduce this preparation
are absent from the workspace. Source authenticity has therefore not
been independently reverified. No training was run.

## 6.3 Baselines

Candidate baselines are BART, PEGASUS, T5, LED, PRIMERA and
BigBird-Pegasus. Checkpoint names and context limits are recorded in
`outputs/tables/model_configurations.csv`. A single BART smoke prediction
was measured; no full-test comparison was run, and all baseline score
cells remain `NOT RUN`.

## 6.4 Hardware

Python 3.12.10, PyTorch 2.15.0+cpu and Transformers were available.
CUDA was unavailable and execution used CPU; GPU memory and GPU throughput
were not measured.

# 7. Evaluation Metrics

ROUGE-n precision, recall and F1 and ROUGE-L are implemented over
case-folded word tokens. BERTScore and embedding similarity are optional
and were not measured in the current run. The BERTScore package is
installed, but no BERTScore evaluation was executed.
Factuality, entity, event, key-fact and numerical-fact coverage require
validated evaluator implementations. Coherence, redundancy, repetition,
compression ratio and readability are clearly defined proxies and are not
evidence of human judgment.

Statistical utilities implement paired percentile bootstrap, paired
permutation testing, Holm-Bonferroni correction and paired Cohen's dz.
No p-value or confidence interval is reported without aligned predictions.

# 8. Results

No full-test model benchmark was executed. One BART test-example smoke
prediction is recorded separately and must not be interpreted as a
comparative result.

| Item | Result |
|---|---|
| Prepared Multi-News rows (train/validation/test) | 41,417 / 5,240 / 5,262 |
| Multi-News schema gate | Eligible; upstream provenance not independently reverified |
| Exact train/validation, train/test, validation/test overlap | 0 / 0 / 0 |
| Production SFT/RL training and checkpoints | NOT RUN / none |
| BART smoke, N=1, ROUGE-1/2/L F1 | 0.2315 / 0.0583 / 0.1158 |
| BART smoke latency / input truncated | 25.13 s / yes |
| Full-test baseline comparison, BERTScore, factuality, ablations and significance | NOT RUN |

The pilot prediction is saved in `reports/multinews/predictions/bart.jsonl`;
its source is `reports/multinews/benchmark_report.json`. No quality or
generalization claim should be inferred from this one example.

# 9. Ablation Study

Ablation configurations for A1, A2, A3, RL, factuality, coverage,
redundancy, KL and independent agents are specified, but no controlled
retraining was performed. All ablations are `NOT RUN`; no performance
values are reported.

# 10. Statistical Analysis

Paired bootstrap, permutation, Holm-Bonferroni and paired Cohen's dz
implementations exist. They cannot be applied to a performance comparison
until every model produces predictions on exactly the same valid test
examples.

# 11. Qualitative Analysis

One BART test-example prediction is saved as a smoke artifact; there is no
full prediction set or multi-model qualitative comparison. The repository
does not present this example as a benchmark.

# 12. Discussion

The strongest defensible result is that the prepared Multi-News files pass
structural and exact-overlap checks, while their upstream provenance remains
unverified. The architecture separation of packing, aggregation and
generation is engineered and testable, but no cooperative-RL benefit was
demonstrated.

The current Multi-News contamination scan found zero exact overlap across
split pairs. Historical NewsSumm overlap findings apply only to that
single-document dataset; near-duplicate leakage in Multi-News remains
unverified.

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