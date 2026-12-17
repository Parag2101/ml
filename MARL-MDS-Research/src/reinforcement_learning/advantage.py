"""Generalized Advantage Estimation and discounted returns."""
from __future__ import annotations

import numpy as np


def generalized_advantage_estimate(rewards, values, dones, gamma: float = 0.99,
                                   gae_lambda: float = 0.95):
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    if not (rewards.shape == values.shape == dones.shape):
        raise ValueError("rewards, values, and dones must have equal shape")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must be in [0,1]")
    advantages = np.zeros_like(rewards)
    gae = 0.0
    next_value = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        nonterminal = 1.0 - dones[index]
        delta = rewards[index] + gamma * next_value * nonterminal - values[index]
        gae = delta + gamma * gae_lambda * nonterminal * gae
        advantages[index] = gae
        next_value = values[index]
    return advantages, advantages + values


def discounted_returns(rewards, gamma: float = 0.99):
    rewards = np.asarray(rewards, dtype=np.float64)
    result = np.zeros_like(rewards)
    value = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        value = rewards[index] + gamma * value
        result[index] = value
    return result
