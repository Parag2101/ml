"""Verify local files against live Zenodo metadata and inspect supported formats."""
from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import requests
from openpyxl import load_workbook

from common import iter_records
from download_dataset import file_hash, parse_checksum

API_URL = "https://zenodo.org/api/records/17670865"


def inspect_format(path: Path) -> Dict[str, Any]:
    suffix = path.suffix.lower()
    result: Dict[str, Any] = {"format": suffix.lstrip(".")}
    if suffix in {".xlsx", ".xlsm"}:
        with zipfile.ZipFile(path) as archive:
            corrupt_member = archive.testzip()
        workbook = load_workbook(path, read_only=True, data_only=True)
        sheet = workbook.active
        result.update(
            opened=True,
            sheet_names=workbook.sheetnames,
            worksheet_dimension=sheet.calculate_dimension(),
            zip_crc_valid=corrupt_member is None,
        )
        workbook.close()
    elif suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            corrupt_member = archive.testzip()
            result.update(opened=True, entries=len(archive.namelist()), crc_valid=corrupt_member is None)
    elif suffix in {".json", ".jsonl"}:
        with path.open(encoding="utf-8") as stream:
            if suffix == ".json":
                json.load(stream)
            else:
                for line_number, line in enumerate(stream, 1):
                    if line.strip():
                        json.loads(line)
        result["opened"] = True
    elif suffix == ".csv":
        import csv
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = sum(1 for _ in csv.reader(stream))
        result.update(opened=True, rows=rows)
    elif suffix == ".parquet":
        import pyarrow.parquet as pq
        result.update(opened=True, rows=pq.ParquetFile(path).metadata.num_rows)
    else:
        result.update(opened=True, inspection="binary format; size and checksum verified")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    root, raw = args.root, args.root / "data" / "raw"
    metadata = requests.get(API_URL, timeout=60)
    metadata.raise_for_status()
    record = metadata.json()
    expected = record.get("files", [])
    checks = []
    for item in expected:
        path = raw / Path(item["key"]).name
        entry: Dict[str, Any] = {"name": item["key"], "expected_size": item["size"],
                                 "expected_checksum": item["checksum"], "exists": path.exists()}
        if path.exists():
            entry["actual_size"] = path.stat().st_size
            algorithm, wanted = parse_checksum(item["checksum"])
            entry["actual_checksum"] = f"{algorithm}:{file_hash(path, algorithm)}"
            entry["size_valid"] = entry["actual_size"] == item["size"]
            entry["checksum_valid"] = entry["actual_checksum"].split(":", 1)[1] == wanted
            entry["format_inspection"] = inspect_format(path)
        checks.append(entry)
    missing = [item["key"] for item in expected if not (raw / Path(item["key"]).name).exists()]
    row_count = None
    workbook_file = next((raw / Path(f["key"]).name for f in expected
                          if Path(f["key"]).suffix.lower() in {".xlsx", ".xlsm"}), None)
    if workbook_file and workbook_file.exists():
        row_count = sum(1 for _ in iter_records(workbook_file))
    report_lines = [
        "# NewsSumm integrity report", "",
        f"- Zenodo record: https://zenodo.org/records/{record['id']}",
        f"- Version: {record.get('metadata', {}).get('version')}",
        f"- License: {record.get('metadata', {}).get('license', {}).get('id')}",
        f"- Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"- Expected files: {len(expected)}; missing files: {len(missing)}",
        f"- Workbook data rows counted: {row_count if row_count is not None else 'not applicable'}",
        "- Published record-count baseline: not supplied in Zenodo metadata.",
        "",
        "## Per-file checks",
        "",
        "| File | Size (bytes) | Size valid | Expected / actual checksum | Checksum valid | Open/format check |",
        "|---|---:|---|---|---|---|",
    ]
    for entry in checks:
        inspection = entry.get("format_inspection", {})
        observed = entry.get("actual_checksum", "missing")
        report_lines.append(f"| {entry['name']} | {entry.get('actual_size', 'missing')} | "
                            f"{entry.get('size_valid', False)} | "
                            f"`{entry['expected_checksum']}` / `{observed}` | "
                            f"{entry.get('checksum_valid', False)} | "
                            f"{inspection.get('opened', False)} ({inspection.get('format', 'N/A')}; "
                            f"CRC valid={inspection.get('zip_crc_valid', inspection.get('crc_valid', 'N/A'))}) |")
    report_lines.extend(["", "No files were extracted or modified."])
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "integrity_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    verified = all(e.get("exists") and e.get("size_valid") and e.get("checksum_valid")
                   and e.get("format_inspection", {}).get("opened") for e in checks)
    if not verified or missing:
        raise RuntimeError("Integrity verification failed; see reports/integrity_report.md")


if __name__ == "__main__":
    main()
