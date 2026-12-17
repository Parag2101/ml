"""Deterministic leakage-aware split for article-summary pairs without cluster IDs."""
from __future__ import annotations
import argparse, hashlib
from pathlib import Path
import pandas as pd

from common import clean_text

def normalized_article_text(value: object) -> str:
    return "" if value is None or pd.isna(value) else clean_text(value).casefold()

def article_group_key(value: object) -> str:
    return hashlib.sha256(normalized_article_text(value).encode("utf-8")).hexdigest()

def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, default=Path(__file__).parents[1]); args = parser.parse_args()
    source = args.root / "data" / "processed" / "newsumm.parquet"
    df = pd.read_parquet(source)
    df["group_key"] = df["article_text"].map(article_group_key)
    df["bucket"] = df["group_key"].map(lambda x: int(x[:8], 16) % 100)
    df["split"] = df["bucket"].map(lambda x: "train" if x < 80 else ("validation" if x < 90 else "test"))
    out = args.root / "data" / "splits"; out.mkdir(parents=True, exist_ok=True)
    df[["example_id", "split", "group_key"]].to_csv(out / "split_manifest.csv", index=False)
    df.drop(columns=["bucket"]).to_parquet(out / "split_records.parquet", index=False)
    print(df["split"].value_counts().to_dict())

if __name__ == "__main__": main()
