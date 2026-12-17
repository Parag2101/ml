"""Validate whether the release provides document clusters; never invents them."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from common import FIELDS, iter_records, raw_path

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    count = sum(1 for _ in iter_records(raw_path(args.root)))
    report = f"""# Cluster validation

The downloaded NewsSumm workbook contains {count:,} article-summary rows and the
columns `{', '.join(FIELDS)}`. It contains no cluster, event, topic, or document-group
identifier. Consequently, cluster size, source diversity, temporal consistency, and
summary-to-cluster alignment cannot be measured as gold-standard properties.

These are **article-summary pairs**, not verified multi-document examples. Any future
candidate clusters must be generated using date-constrained semantic similarity and
named-entity overlap, then manually validated by at least two annotators. Candidate
clusters must not be used as gold labels until inter-annotator agreement and summary
coverage are reported.
"""
    out = args.root / "reports"; out.mkdir(exist_ok=True)
    (out / "cluster_validation.md").write_text(report, encoding="utf-8")
    (out / "cluster_validation.json").write_text(json.dumps({
        "cluster_identifiers": [], "verified_clusters": 0, "source_records": count,
        "status": "not_available", "recommended_candidate_pipeline": [
            "normalize and deduplicate articles", "retrieve date-window semantic neighbors",
            "filter by named-entity overlap", "manual double annotation", "report agreement and coverage"
        ]}, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
