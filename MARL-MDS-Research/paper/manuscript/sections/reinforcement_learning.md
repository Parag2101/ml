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