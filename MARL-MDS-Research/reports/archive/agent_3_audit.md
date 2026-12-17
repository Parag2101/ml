# Agent 3 audit: SFT and reinforcement learning

**Status: no training executed; MDS eligibility gate correctly blocks the task.**

The recorded scan saw 279,549 train rows and 34,664 validation rows but admitted
zero as verified MDS examples. Exclusions were dominated by
`not_multi_document`; each admitted MDS row would require at least two documents,
an explicit cluster ID, and `cluster_ground_truth: true`. Training progress is
zero epochs and zero episodes.

No Torch or Transformers runtime is installed and no trained model checkpoint
was found. The RL trainer and checkpoint code are interfaces, not evidence of
successful learning. SFT checkpoints contain optimizer/scheduler state, but
the inspected trainer does not expose a resume path. Tensor execution,
gradient behavior, checkpoint recovery, reward validity, and actual learning
remain unvalidated without dependencies and eligible MDS data.

An explicitly configured `single_document_sft` mode is a different task and
must not be reported as MDS training.
