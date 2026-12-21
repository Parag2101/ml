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