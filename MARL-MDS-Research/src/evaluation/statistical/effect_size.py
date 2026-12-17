"""Paired Cohen's dz and matched-pair standard deviation."""
from __future__ import annotations

import numpy as np


def cohens_dz(differences: list[float]) -> dict[str, float]:
    if not differences:
        raise ValueError("At least one paired difference is required.")
    values = np.asarray(differences, dtype=np.float64)
    standard_deviation = values.std(ddof=1) if len(values) > 1 else 0.0
    if standard_deviation == 0:
        dz = 0.0 if values.mean() == 0 else float("inf")
    else:
        dz = float(values.mean() / standard_deviation)
    return {"cohens_dz": dz, "mean_difference": float(values.mean()),
            "difference_std": float(standard_deviation), "n": float(len(values))}
