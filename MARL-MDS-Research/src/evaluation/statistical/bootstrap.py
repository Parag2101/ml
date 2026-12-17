"""Paired percentile bootstrap confidence intervals."""
from __future__ import annotations

import numpy as np


def paired_bootstrap(differences: list[float], resamples: int = 1000,
                     seed: int = 13) -> dict[str, float]:
    if not differences:
        raise ValueError("At least one paired difference is required.")
    if resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples.")
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        "mean_difference": float(values.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "resamples": float(resamples),
        "n": float(len(values)),
    }
