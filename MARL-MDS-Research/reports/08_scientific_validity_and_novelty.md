# 08 - Scientific validity and novelty

## Research contribution as implemented

The code combines a deterministic evidence-packing heuristic, feature-hashing and cross-document similarity operations, surface/number/date heuristics, a pretrained seq2seq summarizer adapter, and generic RL training primitives. It does not show trained cooperative policies, joint optimization, verified agent credit assignment on this task, an RL-updated generator, or empirical gains over prior work. Three modules connected in an inference pipeline are not by themselves a multi-agent reinforcement-learning result.

The active project and model name is **MARL-MDS**. `SAGE-MDS RL` and
`CoheraText-RL` are historical/roadmap aliases only. Results from the prior
IndoSumm/CoheraText paper are not results for MARL-MDS.

## Validity blockers

- NewsSumm is the roadmap-primary dataset target, but the checked-in workbook does not verify event-cluster membership or cluster-level gold linkage.
- Prepared Multi-News files contain multiple documents per row and zero measured exact overlap across splits. The upstream files, source provenance, license evidence, cluster semantics, and cluster-gold linkage are not verified; structural non-overlap is not provenance verification.
- No comparative predictions, metric tables, statistical tests, human judgments, trained checkpoints or training curves exist.
- A one-example BART artifact is pilot-only and does not support comparative inference.
- Runtime is CPU-only; CUDA is unavailable, though PyTorch and Transformers are installed.
- Evidence attribution, entity/fact coverage, contradiction detection and factuality are lexical/heuristic or absent. They are not factual verification.
- Literature/papers.csv is an unreviewed placeholder. The project includes citations for BART, PEGASUS, T5, LED, PRIMERA and BigBird-family candidates, but a systematic novelty review and verified bibliographic audit were not conducted here.

## Novelty verdict

**Not established.** The repository describes an architecture and research gap, but novelty must be defended against original summarization, MDS and policy-learning literature with a verified review and experiments. No claim that this system is novel, superior, or publication-validated is warranted from the current evidence.

## Publication risks

P0: no dataset presently passes provenance and cluster/gold verification; no trained model or full benchmark. P1: the RL trainer is not wired end-to-end to A1/A2/A3; KL/SFT anchoring and self-healing are disabled; no validated NLI evaluator. P2: exact roadmap alignment is unverified because its PDF is absent; the systematic literature review remains incomplete. See report 10.

The prior paper “Summarizing India’s News: IndoSumm and CoheraText for
Multi-Document Abstractive Summarization” is cited as prior work only
(DOI: 10.1080/02564602.2026.2703143). It does not report MARL-MDS results.
The systematic literature review remains incomplete.
