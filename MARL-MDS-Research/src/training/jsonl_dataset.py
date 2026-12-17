"""Random-access JSONL data with split checks and explicit exclusion accounting."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping


class DatasetGateError(RuntimeError):
    def __init__(self, message: str, scan: "DatasetScan | None" = None) -> None:
        super().__init__(message)
        self.scan = scan


@dataclass
class DatasetScan:
    path: str
    expected_split: str
    mode: str
    rows_seen: int = 0
    usable_rows: int = 0
    skip_reasons: Counter = field(default_factory=Counter)
    sample_failures: list[dict[str, Any]] = field(default_factory=list)
    offsets: list[int] = field(default_factory=list)

    def record_skip(self, line_number: int, reason: str) -> None:
        self.skip_reasons[reason] += 1
        if len(self.sample_failures) < 20:
            self.sample_failures.append({"line": line_number, "reason": reason})

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["skip_reasons"] = dict(self.skip_reasons)
        value.pop("offsets")
        return value


def _validate_record(record: Mapping[str, Any], expected_split: str,
                     mode: str) -> str | None:
    if record.get("split") != expected_split:
        return f"wrong_split_expected_{expected_split}"
    if not isinstance(record.get("example_id"), str) or not record["example_id"].strip():
        return "missing_example_id"
    documents = record.get("documents")
    if not isinstance(documents, list) or not documents:
        return "missing_documents"
    if any(
        not isinstance(doc, dict)
        or not isinstance(doc.get("text"), str)
        or not doc["text"].strip()
        or not isinstance(doc.get("document_id"), str)
        or not doc["document_id"].strip()
        for doc in documents
    ):
        return "invalid_document"
    if not isinstance(record.get("reference_summary"), str) or not record["reference_summary"].strip():
        return "missing_reference_summary"
    if mode == "mds":
        if len(documents) < 2:
            return "not_multi_document"
        if not isinstance(record.get("cluster_id"), str) or not record["cluster_id"].strip():
            return "missing_cluster_id"
        if record.get("cluster_ground_truth") is not True:
            return "cluster_not_verified"
    elif mode != "single_document_sft":
        raise ValueError(f"Unknown training mode {mode!r}")
    return None


def scan_jsonl(path: Path, expected_split: str, mode: str = "mds") -> DatasetScan:
    if expected_split not in {"train", "validation"}:
        raise DatasetGateError("Training/validation loaders refuse the held-out test split.")
    if not path.is_file():
        raise FileNotFoundError(path)
    scan = DatasetScan(str(path), expected_split, mode)
    with path.open("rb") as stream:
        line_number = 0
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            line_number += 1
            if not raw.strip():
                scan.record_skip(line_number, "blank_line")
                continue
            scan.rows_seen += 1
            try:
                record = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                scan.record_skip(line_number, "invalid_json_or_utf8")
                continue
            if not isinstance(record, Mapping):
                scan.record_skip(line_number, "record_not_object")
                continue
            reason = _validate_record(record, expected_split, mode)
            if reason:
                scan.record_skip(line_number, reason)
                continue
            scan.usable_rows += 1
            scan.offsets.append(offset)
    if scan.usable_rows == 0:
        reasons = dict(scan.skip_reasons)
        raise DatasetGateError(
            f"No usable {mode} examples in {path}; observed {scan.rows_seen} rows, "
            f"exclusions={reasons}. No training was started.",
            scan,
        )
    return scan


class IndexedJsonlDataset:
    """Minimal torch-compatible Dataset; records are loaded on demand, not all at once."""

    def __init__(self, path: Path, expected_split: str,
                 mode: str = "mds") -> None:
        self.path = path
        self.scan = scan_jsonl(path, expected_split, mode)

    def __len__(self) -> int:
        return self.scan.usable_rows

    def __getitem__(self, index: int) -> dict[str, Any]:
        offset = self.scan.offsets[index]
        with self.path.open("rb") as stream:
            stream.seek(offset)
            return json.loads(stream.readline().decode("utf-8"))
