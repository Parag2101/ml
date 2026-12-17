"""Detect exact overlap among split example IDs and normalized source text."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from common import clean_text


def normalized_text(record: dict) -> str:
    documents = record.get("documents") or []
    text = "\n".join(str(document.get("text", "")) for document in documents)
    return clean_text(text).casefold()


def split_keys(path: Path) -> set[str]:
    keys = set()
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            example_id = record.get("example_id")
            if isinstance(example_id, str) and example_id.strip():
                keys.add(f"id:{example_id.strip()}")
            cluster_id = record.get("cluster_id")
            if isinstance(cluster_id, str) and cluster_id.strip():
                keys.add(f"cluster:{cluster_id.strip()}")
            text = normalized_text(record)
            if text:
                document_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                keys.add(f"text:{document_hash}")
            documents = record.get("documents") or []
            if isinstance(documents, list):
                for document in documents:
                    if not isinstance(document, dict):
                        continue
                    document_text = clean_text(document.get("text", "")).casefold()
                    if document_text:
                        document_hash = hashlib.sha256(
                            document_text.encode("utf-8")
                        ).hexdigest()
                        keys.add(f"document:{document_hash}")
    return keys


def contamination(train: Path, validation: Path, test: Path) -> dict[str, object]:
    train_keys = split_keys(train)
    validation_keys = split_keys(validation)
    test_keys = split_keys(test)
    train_test = sorted(train_keys & test_keys)
    validation_test = sorted(validation_keys & test_keys)
    train_validation = sorted(train_keys & validation_keys)
    train_clusters = {key for key in train_keys if key.startswith("cluster:")}
    validation_clusters = {key for key in validation_keys if key.startswith("cluster:")}
    test_clusters = {key for key in test_keys if key.startswith("cluster:")}
    return {
        "train_test_overlap": len(train_test),
        "validation_test_overlap": len(validation_test),
        "train_validation_overlap": len(train_validation),
        "train_test_cluster_overlap": len(train_clusters & test_clusters),
        "validation_test_cluster_overlap": len(validation_clusters & test_clusters),
        "train_validation_cluster_overlap": len(train_clusters & validation_clusters),
        "contamination_detected": bool(train_test or validation_test or train_validation),
        "sample_train_test_overlaps": train_test[:20],
    }
