"""Shared streaming reader and text helpers for the NewsSumm release."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path
from typing import Dict, Iterator

from openpyxl import load_workbook

FIELDS = ("newspaper_name", "published_date", "headline", "article_text",
          "human_summary", "news_category")


def raw_path(root: Path) -> Path:
    return root / "data" / "raw" / "NewsSumm Dataset.xlsx"


def iter_records(path: Path) -> Iterator[Dict[str, object]]:
    """Yield populated columns without loading the workbook into memory."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook.active
    header = next(sheet.iter_rows(values_only=True))
    positions = {str(value).strip(): i for i, value in enumerate(header)
                 if value is not None and str(value).strip()}
    missing = set(FIELDS) - set(positions)
    if missing:
        raise ValueError(f"Required columns missing from release: {sorted(missing)}")
    try:
        for row_number, row in enumerate(sheet.iter_rows(min_row=2, values_only=True), 2):
            record = {field: row[positions[field]] for field in FIELDS}
            record["_row_number"] = row_number
            yield record
    finally:
        workbook.close()


def clean_text(value: object) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text, flags=re.UNICODE))


def record_id(record: Dict[str, object]) -> str:
    payload = "\x1f".join(clean_text(record.get(k, "")) for k in FIELDS)
    return digest(payload)[:24]
