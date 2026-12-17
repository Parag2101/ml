# 08 - Scientific validity and novelty

## Research contribution as implemented

The code combines a deterministic evidence-packing heuristic, feature-hashing and cross-document similarity operations, surface/number/date heuristics, a pretrained seq2seq summarizer adapter, and generic RL training primitives. It does not show trained cooperative policies, joint optimization, verified agent credit assignment on this task, an RL-updated generator, or empirical gains over prior work. Three modules connected in an inference pipeline are not by themselves a multi-agent reinforcement-learning result.

The repository's dominant project name is **MARL-MDS**. `SAGE-MDS RL` appears in the supplied audit brief, but the reviewed project source/manuscript does not establish it as the official name.

## Validity blockers

- NewsSumm data available here has single-document article-summary rows and zero verified event/cluster labels. It cannot support gold MDS training/evaluation as currently serialized.
- The prepared split manifest derives split grouping from article text; the previous overlap report reports intersecting normalized keys across splits. Group-level separation is unavailable.
- No comparative predictions, metric tables, statistical tests, human judgments, trained checkpoints or training curves exist.
- The local pilot is single-document, CPU, one sample and pretrained BART; it supports operational inference only.
- Evidence attribution, entity/fact coverage, contradiction detection and factuality are lexical/heuristic or absent. They are not factual verification.
- Literature/papers.csv is an unreviewed placeholder. The project includes citations for BART, PEGASUS, T5, LED, PRIMERA and BigBird-family candidates, but a systematic novelty review and verified bibliographic audit were not conducted here.

## Novelty verdict

**Not established.** The repository describes an architecture and research gap, but novelty must be defended against original summarization, MDS and policy-learning literature with a verified review and experiments. No claim that this system is novel, superior, or publication-validated is warranted from the current evidence.

## Publication risks

P0: dataset does not instantiate the target task; split overlap evidence; no trained model or scores. P1: RL objective/integration gap and token-level KL sign issue; no factuality evaluator. P2: inconsistent/stale runtime statements, incomplete literature inventory, test assumption fails when optional model is present, and dataset replacement characters. See report 10.

The references visible in manuscript files are candidates, not an independently verified literature review. No DOI or source is invented in this report.
