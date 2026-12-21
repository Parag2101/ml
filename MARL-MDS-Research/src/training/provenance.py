"""Verify that structural split checks are backed by source and license evidence."""
from __future__ import annotations

import json
import hashlib
import re
from pathlib import Path
from typing import Any


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_dataset_provenance(
    manifest_path: Path,
    *,
    require_clusters: bool = True,
) -> dict[str, Any]:
    blockers: list[str] = []
    result: dict[str, Any] = {
        "manifest_path": str(manifest_path),
        "status": "unverified",
        "verified": False,
        "blockers": blockers,
    }
    if not manifest_path.is_file():
        blockers.append("Dataset manifest is missing.")
        return result
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        blockers.append(f"Dataset manifest could not be read: {type(exc).__name__}: {exc}")
        return result
    if not isinstance(manifest, dict):
        blockers.append("Dataset manifest root must be a JSON object.")
        return result

    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict):
        blockers.append("Manifest has no structured provenance record.")
        return result

    source_files = manifest.get("source_files")
    if not isinstance(source_files, dict) or not source_files:
        blockers.append("Manifest has no checksummed source-file inventory.")
        files_available = False
        hashes_match = False
    else:
        files_available = True
        hashes_match = True
        for relative_path, metadata in source_files.items():
            path = Path(relative_path)
            if not path.is_absolute():
                path = manifest_path.parent / path
            expected_hash = metadata.get("sha256") if isinstance(metadata, dict) else None
            if not path.is_file():
                files_available = False
                hashes_match = False
                blockers.append(f"Source file is unavailable: {relative_path}")
            elif not isinstance(expected_hash, str) or not re.fullmatch(
                r"[0-9a-f]{64}", expected_hash
            ):
                hashes_match = False
                blockers.append(f"Source file has no valid SHA-256 entry: {relative_path}")
            elif _file_sha256(path) != expected_hash:
                hashes_match = False
                blockers.append(f"Source file SHA-256 mismatch: {relative_path}")

    required = {
        "source_files_available": "Upstream source files are unavailable.",
        "source_file_hashes_verified": "Upstream source-file hashes are not verified.",
        "source_provenance_verified": "Upstream dataset provenance is not verified.",
        "license_verified": "Dataset licensing is not verified for this use.",
    }
    if require_clusters:
        required.update({
            "cluster_structure_verified": "Event-cluster structure is not verified.",
            "cluster_gold_verified": "Cluster-level gold-summary linkage is not verified.",
        })
    for field, reason in required.items():
        if provenance.get(field) is not True:
            blockers.append(reason)
    if not files_available:
        blockers.append("One or more declared source files are unavailable.")
    if not hashes_match:
        blockers.append("Declared source-file checksums do not all match.")

    result.update({
        "status": "verified" if not blockers else "unverified",
        "verified": not blockers,
        "source": manifest.get("source"),
        "provenance": provenance,
        "source_files_available": files_available,
        "source_file_hashes_match": hashes_match,
        "blockers": blockers,
    })
    return result
