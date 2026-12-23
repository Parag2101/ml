# Abstract

This paper audits MARL-MDS, a prototype comprising deterministic evidence
packing, heuristic cross-document analysis, a generator interface, and
training/evaluation utilities. NewsSumm is the roadmap-primary dataset;
the checked-in workbook does not independently establish event clusters
or cluster-level gold-summary linkage. Prepared Multi-News files are a
separate active-checkout candidate with 41,417/5,240/5,262 train/validation/
test rows and zero measured exact split overlap. Upstream provenance,
licensing, cluster semantics, and gold linkage remain unverified, so the
MDS gate blocks training and evaluation. No production SFT/RL run, trained
MARL-MDS checkpoint, full baseline comparison, or ablation was completed.
One BART example is pilot-only. No comparative performance claim is made.

**Keywords:** multi-document summarization; reinforcement learning;
multi-agent learning; factual consistency; evidence alignment;
abstractive summarization

# 1. Introduction

## 1.1 Background

Automatic summarization condenses source information while preserving
content and readability. Multi-document summarization adds the need to
select evidence across articles, reconcile shared and conflicting claims,
retain provenance and produce a coherent abstractive summary.

## 1.2 Dataset roles and evidence boundary

The roadmap identifies NewsSumm as the primary research target. Its Zenodo
record describes Indian-English multi-document news summarization, but the
checked-in workbook does not provide verified event-cluster membership or
cluster-level gold linkage. The active checkout separately contains prepared
Multi-News splits; their structure can be checked, but upstream files and
authoritative source/license evidence are absent. These datasets are not
silently treated as interchangeable.

## 1.3 Research objectives

The architecture is an explicit sequential inference pipeline. The default
A1/A2 behavior is heuristic; A3 provides generator interfaces and optional
fallbacks. The repository does not establish an end-to-end trainable
cooperative policy or claim that production training has occurred.

## 1.4 Contributions

The implemented contributions are:

1. deterministic A1 packing and heuristic A2 cross-document analysis;
2. explicit gates for dataset provenance, cluster/gold evidence, hardware,
   checkpoints, and split contamination;
3. RL/reward interfaces that are kept distinct from completed training; and
4. an integrity-first record of measured, pilot-only, and `Not Run` results.

No experimental contribution is claimed because no training or model
comparison was executed.

# 2. Related Work

Encoder-decoder summarization systems provide important baselines. BART
uses denoising sequence-to-sequence pretraining [Lewis2020]; PEGASUS uses
gap-sentence generation [Zhang2020]; T5 formulates language tasks as text
generation [Raffel2020]. LED and BigBird address long-document context
through more efficient attention [Beltagy2020,Zaheer2020]. PRIMERA provides
multi-document pretraining by entity-based sentence masking [Xiao2022].
The published Multi-News dataset is a multi-document summarization resource
[Fabbri2019], but that fact does not independently verify the provenance or
cluster/gold linkage of prepared files in this checkout. NewsSumm is the
roadmap-primary Indian-English target [Motghare2025]. A prior publication
describes IndoSumm and CoheraText [MotghareAgarwalAgrawal2026]; its data and
results are prior work, not MARL-MDS evidence. `SAGE-MDS RL` and
`CoheraText-RL` are historical roadmap aliases; this manuscript uses only
the current model name MARL-MDS.

The Crossref record for the cited prior article lists Manish Motghare,
Megha Agarwal, and Avinash Agrawal as its authors, reports affiliations
there to Nagpur University and Stanford University, and records Suvidha
Foundation NGO as a funder. This metadata describes that prior article only;
it does not establish this manuscript's authors, affiliations, or funding.

PPO is a clipped policy-gradient method [Schulman2017]. Repository RL
utilities do not constitute a verified PPO run: no training factory wires
the production A1/A2/A3 inference flow to learned policies, no MARL-MDS
checkpoint exists, and SFT/KL anchoring is disabled. The repository makes
no established empirical or novelty claim.

# 3. Methodology

## 3.1 Formalization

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

## 3.3 Reinforcement learning and anchoring

Generic RL modules include PPO/REINFORCE and actor-critic utilities, GAE,
discounted returns, action masking, checkpoint/RNG recovery and
shared/local reward helpers. They are not wired into a trainable A1/A2/A3
system. The PPO configuration sets
`clip_epsilon=0.2`, `value_coefficient=0.5`,
`entropy_coefficient=0.01`, `kl_coefficient=0.02`, and
`max_gradient_norm=0.5`.

The reward interface defines weights of 0.30 ROUGE, 0.20 semantic,
0.25 factuality, 0.15 coverage, 0.05 redundancy and 0.05 length.
It refuses to compute a combined reward if a required component is missing.
Thus no weight combination is presented as an observed experimental result.

No production RL checkpoint exists and no data-backed MARL episode was
completed. KL/SFT anchoring and self-healing decoding are disabled pending
implementation and verification. The dataset provenance gate blocks use.

# 4. Experimental Protocol

## 4.1 NewsSumm

NewsSumm is the roadmap-primary dataset and is described by Zenodo record
17670865 as Indian-English multi-document news summarization. The checked-in
workbook contains article-summary rows; event-cluster membership and
cluster-level reference linkage are not verified. It is not admitted for
MDS training/evaluation.

## 4.2 Active Multi-News checkout

Prepared Multi-News JSONL contains 41,417 train, 5,240 validation, and 5,262
test rows. Exact overlap checks report zero intersecting train/validation,
train/test, and validation/test keys. The split manifest records file sizes,
row counts, and SHA-256 values. Upstream files and authoritative license
evidence are absent; event-cluster semantics and cluster-gold linkage are
unverified. Therefore it fails the full provenance gate.

## 4.3 Baselines

The requested matrix is PEGASUS, BART, T5, PRIMERA, LED, BigBird-Pegasus,
and MARL-MDS. Full-test runs are `Not Run`. Pretrained model checkpoints
must pass local/network, license, adaptation, and hardware preflight before
loading; MARL-MDS has no trained checkpoint.

## 4.4 Hardware

Python 3.12.10 and PyTorch 2.15.0+cpu were observed. CUDA is unavailable,
GPU count is zero, and GPU VRAM is `N/A`; the execution mode is CPU-only.
Full SFT/RL and comparable baseline runs were not executed.

## 4.5 Evaluation measures and metric status

Repository code includes custom ROUGE-1/2/L/Lsum, optional BERTScore,
lexical coverage/redundancy/compression proxies, and paired bootstrap,
permutation, and Holm utilities. These implementations do not constitute
measured benchmark results. BERTScore, NLI/factuality, unsupported and
contradiction rates, broad coverage/diversity, robustness slices, efficiency
across models, confidence intervals, corrected tests, and human evaluation
are `Not Run` or `N/A`. The one-example BART ROUGE artifact is pilot-only.
Metric implementations/versions must be recorded with future predictions.

# 5. Results

No full-test model benchmark, production SFT/RL, or A0-A7 ablation was
executed. The current gate blocks benchmark eligibility because data
provenance and cluster/gold linkage are unverified.

| Item | Measured result |
|---|---:|
| Multi-News split rows (train/validation/test) | 41,417 / 5,240 / 5,262 |
| Exact train/validation, train/test, validation/test overlap | 0 / 0 / 0 |
| Source provenance / license / cluster-gold verification | Not Run |
| Production SFT/RL and MARL-MDS checkpoint | Not Run / none |
| Full seven-model benchmark and A0-A7 | Not Run |
| BART ROUGE-1/2/L F1, one example | 0.2315 / 0.0583 / 0.1158 (pilot-only) |
| BERTScore, NLI/factuality, efficiency, statistics, human evaluation | Not Run |

The pilot values are historical one-example smoke metrics and are not
eligible as a validated MDS benchmark. No generalization, superiority, or
causal ablation claim is made.

## 5.2 Ablation status

A0 (complete system), A1 (SFT-only/no RL), A2 (without Hamilton Packing),
A3 (without Cross-Document Aggregation), A4 (without generator RL), A5
(without factuality reward), A6 (without coverage reward), and A7 (without
redundancy penalty) are all `Not Run`. No valid training data, integrated
MARL checkpoint, component-switch protocol, or saved predictions are
available. KL sensitivity and independent-agent comparisons are separate
future analyses, not additional completed ablations.

## 5.3 Statistical analysis status

Paired bootstrap CIs, paired significance tests, Holm correction, and
effect sizes are `Not Run`. Utilities exist, but no aligned, provenance-
verified prediction files are available for a model comparison.

## 5.4 Qualitative and human-evaluation status

One historical BART test example is available as pilot-only evidence. It
does not pass the current MDS provenance gate and is not presented as a
representative case study. Blinded human evaluation and inter-annotator
agreement are `Not Run`.

# 6. Discussion

The source establishes a modular inference prototype and testable helper
interfaces, not an empirically validated MARL-MDS system. Multi-News exact
split overlap is zero, but this does not establish source authenticity,
license, cluster semantics, or cluster-level gold references. NewsSumm
remains the primary target but needs a verified cluster mapping. No
cooperative-RL benefit or comparative quality result was demonstrated.

# 7. Limitations

- NewsSumm cluster membership and cluster-gold linkage are unverified.
- Multi-News source files and authoritative license evidence are absent.
- A1/A2 are heuristic; A3 has no SFT/RL checkpoint; the trainer is not wired
  end-to-end to the three inference agents.
- CUDA/GPU is unavailable; full training and comparable benchmark runs are
  `Not Run`.
- NLI/factuality and blinded human evaluation are `Not Run`.
- Exact overlap checks do not prove semantic deduplication.
- The roadmap PDF is absent from the workspace; exact required subsection
  alignment and journal style are therefore unverified.
- Author-specific metadata remains `[AUTHOR TO CONFIRM]`.

# 8. Conclusion

MARL-MDS is a prototype, not a validated MDS model. The next valid
experimental step is to verify the NewsSumm or Multi-News provenance,
license, event clusters, and cluster-level gold references; then freeze
the split, integrate and train the agents, and run a common seven-model
protocol before making performance claims.

# 9. Data and Code Availability

NewsSumm is described by Zenodo record 17670865 (DOI
10.5281/zenodo.17670865; CC BY 4.0). The checked-in workbook's cluster
structure and cluster-level gold linkage remain unverified. Multi-News
prepared split hashes, row counts, and sizes are in
`data/multinews/dataset_manifest.json`; upstream files are not checked in
and source/license/cluster/gold provenance is unverified. Code is in the
repository. No trained MARL-MDS checkpoint is available.

# 10. Declarations

## 10.1 Ethics

News content can contain errors, sensitive events, and publication bias.
Source attribution is not a factuality guarantee. Future use requires
verified dataset rights, privacy review where applicable, factual review,
and responsible presentation. Any human study requires prior ethics
review and informed consent; no human evaluation was run.

## 10.2 Author and funding declarations

Authors and affiliations, including any CMU affiliation or relationship:
[AUTHOR TO CONFIRM]. Contributions: [AUTHOR TO CONFIRM]. Funding: [AUTHOR
TO CONFIRM]. Conflicts of interest: [AUTHOR TO CONFIRM]. AI usage:
[AUTHOR TO CONFIRM; state whether GPT-5.3 or any other generative-AI tool
was used and describe the scope; this audit does not assert GPT-5.3 use].
Ethics approval: [AUTHOR TO CONFIRM if human-subject work is later conducted].
No affiliation or author-specific disclosure is inferred from cited prior work.