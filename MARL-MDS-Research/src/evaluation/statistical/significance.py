"""Dependency-light paired permutation test and paired bootstrap p-value."""
from __future__ import annotations

import numpy as np


def paired_permutation(differences: list[float], resamples: int = 1000,
                       seed: int = 13) -> dict[str, float]:
    if not differences:
        raise ValueError("At least one paired difference is required.")
    values = np.asarray(differences, dtype=np.float64)
    observed = abs(float(values.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(resamples, len(values)))
    sampled = (signs * np.abs(values)).mean(axis=1)
    p_value = (1 + np.sum(np.abs(sampled) >= observed)) / (resamples + 1)
    return {"observed_mean_difference": float(values.mean()),
            "p_value": float(p_value), "resamples": float(resamples),
            "n": float(len(values))}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    if any(p < 0 or p > 1 for p in p_values):
        raise ValueError("p-values must be in [0,1].")
    ordered = sorted(range(len(p_values)), key=p_values.__getitem__)
    corrected = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(ordered):
        value = min(1.0, (len(p_values) - rank) * p_values[index])
        value = max(running, value)
        running = value
        corrected[index] = value
    return corrected
