# Training pipeline and eligibility

## Dataset gate

The trainer accepts only the `train` and `validation` JSONL splits. In MDS mode,
every example must have at least two non-empty documents, a non-null `cluster_id`,
`cluster_ground_truth: true`, and a non-empty reference summary. No clusters are
inferred from article text or metadata. Invalid rows are counted with exclusion
reasons; they are not silently included or rewritten. The held-out test split is
refused by the loader.

Run the full split audit before allocating a model:

```powershell
python src/training/check_training_data.py
```

The scanner writes `reports/training_gate.md` and `reports/training_gate.json`.
If either split has no eligible MDS examples, training exits before importing
PyTorch/Transformers or loading model weights.

## Supervised fine-tuning

Optional ML packages are in `requirements-optional.txt`. Select an appropriate
PyTorch build for the host, then install Transformers and run:

```powershell
python -m pip install -r requirements-optional.txt
python src/training/train_sft.py --config configs/training_sft.yaml
```

The checked-in config uses MDS mode and will be blocked on the current NewsSumm
release. `--mode single_document_sft` is an explicit research choice for
article-summary fine-tuning; it must not be reported as MDS training. Inputs and
references exceeding configured token limits raise an error instead of being
silently truncated. Checkpoints are selected using full validation loss. Optional
generation metrics can be limited to a fixed validation prefix; the loss still uses
the full validation split.

## On-policy RL components

`src/reinforcement_learning/` includes masked categorical A1/A2 actor-critic
policies, rollout collection, discounted returns, GAE, REINFORCE, actor-critic,
clipped PPO, optional reference-policy KL, reward credit assignment, and resumable
policy/optimizer/RNG checkpoints. `sequence_ppo_loss` provides a token-masked PPO
objective for a seq2seq adapter that supplies old/new token log probabilities,
values, returns, entropy, and padding masks. Agent-specific model integrations and
measured reward evaluators must be injected; no evaluator or reward is fabricated.

For generated tokens sampled from the current policy, the token-level reference
penalty is the masked sample mean of
`log pi_current(token) - log pi_reference(token)`. It estimates
`KL(pi_current || pi_reference)` over sampled tokens and can be negative on a
finite sample; it is not the exact distributional KL. Padding is excluded. The
sequence loss uses this sign convention, but it is a standalone utility and is
not wired into the current generator training pipeline.

The generic multi-agent runner expects a Python factory returning configured
environment/policy/optimizer adapters:

```powershell
python src/training/train_marl.py --agent-factory your_module:build_training
```

The factory receives `train_path`, `validation_path`, and the values in
`configs/training_marl.yaml`. The gate runs first; only after both splits pass does
the command import the configured factory. A production factory must use train
examples for rollouts, validation only for selection, and reserve the test split
until the final frozen evaluation. Reward components such as factuality or semantic
similarity are required inputs, not default constants.

## Current execution status

Infrastructure tests use synthetic records only to verify interfaces and guards;
they are not dataset clusters or performance evidence. No model is downloaded and
no SFT/RL episode is claimed unless its run emits its own result artifacts. The
current NewsSumm release has single article-summary rows and no verified event
clusters, so MDS training should remain blocked. See
`reports/training_gate.md` for the scanned counts and current machine dependency
status.
