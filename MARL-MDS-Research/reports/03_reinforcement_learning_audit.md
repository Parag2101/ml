# 03 - Reinforcement-learning audit

## What is actually implemented

The repository includes generic PPO, REINFORCE and one-step actor-critic helpers. `configs/training_marl.yaml` selects PPO, gamma 0.99, GAE lambda 0.95 and 1,000 episodes. A1/A2 environments expose discrete actions. The trainer accepts arbitrary policy/environment factories. No verified MDS training episode was run; `src/training/train_marl.py` requires an externally supplied `--agent-factory`, and no default factory connects the actual A1/A2/A3 inference pipeline to those policies. A3's pretrained generator is not updated by this generic discrete PPO loop.

## Mathematical components observed

- State: dataclasses for packing, pairwise aggregation, and generated-token state; IDs/provenance are side-channel.
- Actions: A1 select/reject/stop; A2 align/preserve; A3 token IDs in a separate environment.
- Policy: two-layer tanh MLP actor/critic; categorical action sampling and masks.
- Rollout: stores observations, actions, old log probabilities, values, rewards, done flags, optional reference logits.
- Returns: discounted return and GAE are implemented with terminal masking.
- PPO: clipped ratio objective, MSE value loss, entropy term, optional categorical KL, global gradient clipping and optimizer steps.
- REINFORCE: detached return-weighted log-probability with optional entropy.
- Actor-critic: advantage = return - detached value, actor/value/entropy loss.
- Checkpoint/resume helpers exist in the generic trainer; no experiment checkpoint was produced.

## Controlled synthetic check

On CPU, a synthetic PPO batch updated the policy actor head (L1 parameter delta 0.1599999), with actor loss 0.150563 and gradient norm 1.28175. This verifies a narrow optimizer path only; it is not training on NewsSumm, does not verify reward quality, episode semantics or convergence, and does not validate multi-agent learning.

## Findings / mathematical risks

1. **Fixed in this follow-up:** `sequence_ppo_loss` now uses `new_token_log_probabilities - reference_token_log_probabilities` for the sampled-token estimate of KL(current || reference), with padding masked. Two regression tests assert sign/gradient direction and padding exclusion. This estimate can be negative on an individual finite sample; it is not the exact non-negative distributional KL.
2. The discrete `ppo_update` uses `categorical_kl(reference_logits, logits)` and is distinct from the token-level approximation; do not assume the former makes the latter correct.
3. Default A1/A2 inference policies are deterministic heuristics; the presence of RL code/configuration does not make those agents trained.
4. `CombinedReward` requires all six normalized components but the default inference `DEFAULT_REWARDS` uses only ROUGE-L, lexical coverage, repeated-token and length terms. BERTScore is optional and factuality is only an injected callback. No measured shared reward is connected to the training entry point.
5. No experiment logs establish reward calibration, gradient health on real actions, frozen reference policy behavior, convergence, checkpoint recovery or validation selection for RL.

## Status

**RL learning: not validated.** The token-level sign defect is corrected, generic trainer/checkpoint behavior has been smoke-tested on a synthetic environment, and a synthetic policy step changes weights. The prepared Multi-News data passes structural and exact-overlap gates, but upstream provenance is not independently verified. MARL-MDS training, policy integration, and scientific effectiveness remain unproven; no production training was run.
