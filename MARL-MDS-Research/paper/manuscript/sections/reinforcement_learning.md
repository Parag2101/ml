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