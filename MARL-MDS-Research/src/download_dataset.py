"""Download every file listed in the official Zenodo record with resume support."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import requests

RECORD_URL = "https://zenodo.org/api/records/17670865"
CHUNK_SIZE = 1024 * 1024


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_checksum(value: str) -> tuple[str, str]:
    algorithm, separator, expected = value.partition(":")
    if not separator or algorithm.lower() not in hashlib.algorithms_available:
        raise ValueError(f"Unsupported Zenodo checksum: {value}")
    return algorithm.lower(), expected.lower()


def download_file(item: Dict[str, Any], destination: Path, logger: logging.Logger) -> None:
    expected_size = int(item["size"])
    checksum_type, checksum = parse_checksum(item["checksum"])
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        partial_size = partial.stat().st_size
        if partial_size == expected_size and file_hash(partial, checksum_type) == checksum:
            partial.replace(destination)
            logger.info("Completed previously interrupted download: %s", destination.name)
            return
        if partial_size >= expected_size:
            logger.warning("Discarding oversized or checksum-invalid partial file %s", partial.name)
            partial.unlink()
    if destination.exists():
        if destination.stat().st_size == expected_size and file_hash(destination, checksum_type) == checksum:
            logger.info("Already verified; skipping %s", destination.name)
            return
        logger.warning("Existing file failed verification; preserving it as .invalid")
        destination.replace(destination.with_name(destination.name + ".invalid"))

    url = item.get("links", {}).get("content") or item["links"]["self"]
    for attempt in range(1, 6):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                if offset and response.status_code != 206:
                    logger.warning("Server did not resume partial file; restarting %s", destination.name)
                    partial.unlink(missing_ok=True)
                    offset = 0
                    response.close()
                    continue
                response.raise_for_status()
                mode = "ab" if offset else "wb"
                with partial.open(mode) as output:
                    downloaded = offset
                    for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                        if not chunk:
                            continue
                        output.write(chunk)
                        downloaded += len(chunk)
                        print(f"\r{destination.name}: {downloaded:,}/{expected_size:,} bytes "
                              f"({downloaded * 100 / expected_size:.1f}%)", end="", flush=True)
                print()
            actual_size = partial.stat().st_size
            actual_hash = file_hash(partial, checksum_type)
            if actual_size != expected_size or actual_hash != checksum:
                partial.unlink(missing_ok=True)
                raise ValueError(f"Verification failed for {destination.name}: "
                                 f"expected {expected_size} bytes/{checksum}, got {actual_size}/{actual_hash}")
            partial.replace(destination)
            logger.info("Downloaded and verified %s (%d bytes; %s:%s)",
                        destination.name, actual_size, checksum_type, actual_hash)
            return
        except (requests.RequestException, OSError) as exc:
            logger.warning("Attempt %d/5 failed for %s: %s", attempt, destination.name, exc)
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 30))


def build_manifest(metadata: Dict[str, Any], files: list[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "record_id": metadata["id"],
        "doi": metadata.get("doi"),
        "version": metadata.get("metadata", {}).get("version"),
        "title": metadata.get("metadata", {}).get("title"),
        "publication_date": metadata.get("metadata", {}).get("publication_date"),
        "access_right": metadata.get("metadata", {}).get("access_right"),
        "license": metadata.get("metadata", {}).get("license", {}),
        "creators": metadata.get("metadata", {}).get("creators", []),
        "published_metadata": {
            key: metadata.get("metadata", {}).get(key)
            for key in ("description", "keywords", "dates", "resource_type", "journal", "language")
        },
        "record_url": RECORD_URL.replace("/api", ""),
        "metadata_checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[1])
    args = parser.parse_args()
    root = args.root
    raw = root / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    logs = raw / "download_log.txt"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(logs, encoding="utf-8"), logging.StreamHandler(sys.stdout)])
    logger = logging.getLogger("newsumm-download")
    response = requests.get(RECORD_URL, timeout=60)
    response.raise_for_status()
    metadata = response.json()
    listed_files = metadata.get("files", [])
    if not listed_files:
        raise RuntimeError("Zenodo metadata lists no downloadable files.")
    required_bytes = sum(int(item["size"]) for item in listed_files)
    free_bytes = shutil.disk_usage(raw).free
    logger.info("Zenodo requires %d bytes; free disk space is %d bytes", required_bytes, free_bytes)
    if free_bytes < required_bytes:
        raise OSError(f"Insufficient storage: need {required_bytes} bytes for dataset files; "
                      f"{free_bytes} bytes available. Free space or choose another --root before download.")
    manifest = build_manifest(metadata, listed_files)
    manifest_path = raw / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    for item in listed_files:
        filename = Path(item["key"]).name
        download_file(item, raw / filename, logger)
    manifest["downloaded_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("All %d Zenodo files downloaded and verified.", len(listed_files))


if __name__ == "__main__":
    main()
