"""Append-only CSV experiment metrics and plot generation."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Any


class CsvMetricsLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: Mapping[str, Any]) -> None:
        exists = self.path.exists()
        keys = list(row)
        with self.path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            if not exists:
                writer.writeheader()
            writer.writerow(dict(row))


def plot_metric_csv(csv_path: Path, output_path: Path) -> None:
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with csv_path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No training metrics in {csv_path}")
    fig, axis = plt.subplots(figsize=(9, 5))
    for metric in ("train_loss", "validation_loss", "reward", "kl", "entropy"):
        points = [(int(row.get("step") or row.get("epoch") or i),
                   float(row[metric])) for i, row in enumerate(rows)
                  if row.get(metric) not in (None, "", "None")]
        if points:
            axis.plot([point[0] for point in points], [point[1] for point in points],
                      marker="o", label=metric)
    if not axis.lines:
        raise ValueError(f"No plottable training metrics in {csv_path}")
    axis.set_xlabel("Training step / epoch")
    axis.set_ylabel("Measured metric")
    axis.set_title("Training and validation history")
    axis.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
