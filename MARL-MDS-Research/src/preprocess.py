"""Create normalized Parquet records while preserving exclusion reasons."""
from __future__ import annotations
import argparse
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from common import clean_text, digest, iter_records, raw_path, record_id, words

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    processed = args.root / "data" / "processed"; processed.mkdir(parents=True, exist_ok=True)
    writer = None
    batch = []
    total = 0
    for r in iter_records(raw_path(args.root)):
        item = {k: clean_text(r[k]) for k in ("newspaper_name","published_date","headline","article_text","human_summary","news_category")}
        item.update(example_id=record_id(r), article_words=words(item["article_text"]),
                    summary_words=words(item["human_summary"]), exclusion_reason="")
        if not item["article_text"] or not item["human_summary"]:
            item["exclusion_reason"] = "missing_article_or_summary"
        batch.append(item)
        total += 1
        if len(batch) >= 5000:
            table = pa.Table.from_pylist(batch)
            if writer is None:
                writer = pq.ParquetWriter(processed / "newsumm.parquet", table.schema)
            writer.write_table(table)
            batch.clear()
    if batch:
        table = pa.Table.from_pylist(batch)
        if writer is None:
            writer = pq.ParquetWriter(processed / "newsumm.parquet", table.schema)
        writer.write_table(table)
    if writer is not None:
        writer.close()
    print(f"wrote {total} records to {processed / 'newsumm.parquet'}")

if __name__ == "__main__":
    main()
