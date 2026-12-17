"""Export the honest article-summary schema for downstream agents."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path(__file__).parents[1]); args = parser.parse_args()
    df = pd.read_parquet(args.root / "data" / "splits" / "split_records.parquet")
    out = args.root / "data" / "splits"; out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for _, r in df[df.split == split].iterrows():
                f.write(json.dumps({"example_id": r.example_id, "cluster_id": None,
                    "documents": [{"document_id": r.example_id, "source": r.newspaper_name,
                                   "date": r.published_date, "headline": r.headline, "text": r.article_text}],
                    "reference_summary": r.human_summary, "split": split}, ensure_ascii=False) + "\n")
    (args.root / "data" / "splits" / "dataset_manifest.json").write_text(json.dumps({
        "schema": "single-document article-summary fallback", "cluster_id": None,
        "cluster_ground_truth": False, "source": "https://zenodo.org/records/17670865",
        "seed": "sha256(example article text)", "splits": {"train": .8, "validation": .1, "test": .1}
    }, indent=2), encoding="utf-8")

if __name__ == "__main__": main()
