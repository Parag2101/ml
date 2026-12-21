"""Prepare a cleaned, verified-MDS JSONL dataset with cluster-disjoint splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Iterable


def normalize(text: str) -> str:
    text = text.replace("NEWLINE_CHAR", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().casefold()


def word_shingles(text: str, size: int = 5) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text)
    if len(words) < size:
        return {tuple(words)} if words else set()
    return {tuple(words[index:index + size]) for index in range(len(words) - size + 1)}


def shingle_similarity(left: str, right: str) -> float:
    left_shingles = word_shingles(left)
    right_shingles = word_shingles(right)
    if not left_shingles or not right_shingles:
        return 0.0
    return len(left_shingles & right_shingles) / len(left_shingles | right_shingles)


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_official_source(src_path: Path, tgt_path: Path, split_name: str,
                         source_name: str) -> Iterable[dict]:
    src_lines = src_path.read_text(encoding="utf-8").splitlines()
    tgt_lines = tgt_path.read_text(encoding="utf-8").splitlines()
    if len(src_lines) != len(tgt_lines):
        raise ValueError(
            f"Source/target line mismatch for {source_name}: "
            f"{len(src_lines)} != {len(tgt_lines)}"
        )
    for row_index, (source_text, target_text) in enumerate(zip(src_lines, tgt_lines)):
        documents = [
            {
                "document_id": f"{source_name}-{row_index:06d}-doc-{document_index}",
                "source": "Multi-News",
                "date": None,
                "headline": None,
                "text": normalize(raw_document),
            }
            for document_index, raw_document in enumerate(source_text.split("|||||"))
        ]
        yield {
            "source_example_id": f"mn-{source_name}-{row_index:06d}",
            "source_row_index": row_index,
            "documents": documents,
            "reference_summary": normalize(target_text),
            "split": split_name,
        }


def clean_documents(documents: list[dict], near_threshold: float):
    exact_seen = set()
    cleaned = []
    exclusions = []
    for document in documents:
        text = normalize(document["text"])
        digest = text_hash(text)
        if not text:
            exclusions.append((document, "empty_document"))
            continue
        if digest in exact_seen:
            exclusions.append((document, "exact_duplicate_document"))
            continue
        if any(shingle_similarity(text, retained["text"]) >= near_threshold
               for retained in cleaned):
            exclusions.append((document, "near_duplicate_document"))
            continue
        exact_seen.add(digest)
        retained = dict(document)
        retained["text"] = text
        cleaned.append(retained)
    return cleaned, exclusions


def prepare(source_dir: Path, output_dir: Path, seed: int,
            near_threshold: float) -> dict:
    output_paths = [
        output_dir / name
        for name in (
            "train.jsonl",
            "validation.jsonl",
            "test.jsonl",
            "dataset_manifest.json",
            "excluded_rows.jsonl",
        )
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing prepared-data evidence: "
            + ", ".join(str(path) for path in existing)
        )

    raw_records = []
    source_paths = []
    for source_name, split_name in (
        ("train", "train"),
        ("val", "validation"),
        ("test", "test"),
    ):
        src_path = source_dir / f"{source_name}.src.cleaned"
        tgt_path = source_dir / f"{source_name}.tgt"
        source_paths.extend((src_path, tgt_path))
        raw_records.extend(read_official_source(
            src_path,
            tgt_path,
            split_name,
            source_name,
        ))

    clusters = {}
    exact_cluster_duplicates = 0
    removed_exact_documents = 0
    removed_near_documents = 0
    excluded_row_reasons = Counter()
    excluded_document_reasons = Counter()
    exclusions = []
    removed_short_clusters = 0
    for record in raw_records:
        documents, document_exclusions = clean_documents(record["documents"], near_threshold)
        for document, reason in document_exclusions:
            exclusions.append({
                "kind": "document",
                "source_example_id": record["source_example_id"],
                "source_row_index": record["source_row_index"],
                "split": record["split"],
                "document_id": document["document_id"],
                "reason": reason,
            })
            excluded_document_reasons[reason] += 1
            removed_exact_documents += reason == "exact_duplicate_document"
            removed_near_documents += reason == "near_duplicate_document"
        row_reasons = []
        if len(documents) < 2:
            removed_short_clusters += 1
            row_reasons.append("not_multi_document")
        if not record["reference_summary"]:
            row_reasons.append("missing_reference_summary")
        if row_reasons:
            for reason in row_reasons:
                exclusions.append({
                    "kind": "row",
                    "source_example_id": record["source_example_id"],
                    "source_row_index": record["source_row_index"],
                    "split": record["split"],
                    "reason": reason,
                })
                excluded_row_reasons[reason] += 1
            continue

        document_hashes = sorted(text_hash(document["text"]) for document in documents)
        cluster_id = "mn-" + hashlib.sha256(
            "\n".join(document_hashes).encode("utf-8")
        ).hexdigest()[:24]
        if cluster_id in clusters:
            exact_cluster_duplicates += 1
            exclusions.append({
                "kind": "row",
                "source_example_id": record["source_example_id"],
                "source_row_index": record["source_row_index"],
                "split": record["split"],
                "reason": "exact_duplicate_cluster",
            })
            excluded_row_reasons["exact_duplicate_cluster"] += 1
            continue
        clusters[cluster_id] = {
            "source_example_id": record["source_example_id"],
            "example_id": cluster_id,
            "cluster_id": cluster_id,
            "cluster_ground_truth": False,
            "documents": [
                {
                    **document,
                    "document_id": f"{cluster_id}-doc-{index}",
                }
                for index, document in enumerate(documents)
            ],
            "reference_summary": record["reference_summary"],
            "source_split": record["split"],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    cross_cluster_document_duplicates = 0
    removed_cross_cluster_short_clusters = 0
    reserved_document_hashes = set()
    unique_clusters = {}
    for cluster_id in sorted(clusters):
        record = clusters[cluster_id]
        retained_documents = []
        for document_index, document in enumerate(record["documents"]):
            document_digest = text_hash(document["text"])
            if document_digest in reserved_document_hashes:
                cross_cluster_document_duplicates += 1
                exclusions.append({
                    "kind": "document",
                    "source_example_id": record["source_example_id"],
                    "split": record["source_split"],
                    "document_id": document["document_id"],
                    "reason": "cross_cluster_duplicate_document",
                })
                excluded_document_reasons["cross_cluster_duplicate_document"] += 1
                continue
            retained_documents.append({
                **document,
                "document_id": f"{cluster_id}-doc-{document_index}",
            })
            reserved_document_hashes.add(document_digest)
        if len(retained_documents) < 2:
            removed_cross_cluster_short_clusters += 1
            reason = "fewer_than_two_documents_after_cross_cluster_deduplication"
            exclusions.append({
                "kind": "row",
                "source_example_id": record["source_example_id"],
                "split": record["source_split"],
                "reason": reason,
            })
            excluded_row_reasons[reason] += 1
            continue
        document_hashes = sorted(text_hash(document["text"]) for document in retained_documents)
        resolved_cluster_id = "mn-" + hashlib.sha256(
            "\n".join(document_hashes).encode("utf-8")
        ).hexdigest()[:24]
        record["cluster_id"] = resolved_cluster_id
        record["documents"] = [
            {
                **document,
                "document_id": f"{resolved_cluster_id}-doc-{index}",
            }
            for index, document in enumerate(retained_documents)
        ]
        unique_clusters[resolved_cluster_id] = record

    split_counts = Counter()
    for cluster_id in sorted(unique_clusters):
        record = unique_clusters[cluster_id]
        bucket = int(hashlib.sha256(
            f"{seed}:{cluster_id}".encode("utf-8")
        ).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 80 else ("validation" if bucket < 90 else "test")
        record["example_id"] = f"{cluster_id}-{split}"
        record["split"] = split
        record.pop("source_example_id")
        record.pop("source_split")
        split_counts[split] += 1

    exclusion_path = output_dir / "excluded_rows.jsonl"
    exclusion_path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in exclusions),
        encoding="utf-8",
    )
    for split in ("train", "validation", "test"):
        path = output_dir / f"{split}.jsonl"
        records = [
            record for record in unique_clusters.values()
            if record["split"] == split
        ]
        path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )

    manifest = {
        "schema": "multi-document event-cluster article-summary",
        "dataset_role": "active_checkout_candidate_not_roadmap_primary",
        "source": "Hugging Face alexfabbri/multi_news",
        "license": "Not independently verified",
        "cluster_id": "sha256(sorted normalized document hashes)[:24]",
        "cluster_ground_truth": False,
        "strict_group_disjoint": True,
        "provenance": {
            "status": "unverified",
            "source_files_available": True,
            "source_file_hashes_recorded": True,
            "source_file_hashes_verified": False,
            "source_provenance_verified": False,
            "license_verified": False,
            "cluster_structure_verified": False,
            "cluster_gold_verified": False,
            "blockers": [
                "Source file hashes are recorded but are not compared against an authoritative checksum.",
                "Recorded source hashes do not independently verify the files' upstream origin.",
                "Dataset licensing must be checked against an authoritative source.",
                "Event-cluster semantics and reference-summary linkage require independent verification.",
            ],
        },
        "source_files": {
            os.path.relpath(path, output_dir).replace(os.sep, "/"): {
                "bytes": path.stat().st_size,
                "sha256": file_hash(path),
            }
            for path in source_paths
        },
        "seed": seed,
        "deduplication": {
            "exact_document_text": True,
            "exact_cluster_documents": True,
            "near_document_shingles": {
                "size": 5,
                "jaccard_threshold": near_threshold,
            },
        },
        "counts": {
            "source_rows": len(raw_records),
            "unique_clusters": len(unique_clusters),
            "train": split_counts["train"],
            "validation": split_counts["validation"],
            "test": split_counts["test"],
            "removed_short_clusters": removed_short_clusters,
            "removed_exact_duplicate_documents": removed_exact_documents,
            "removed_near_duplicate_documents": removed_near_documents,
            "removed_exact_duplicate_clusters": exact_cluster_duplicates,
            "removed_cross_cluster_duplicate_documents": cross_cluster_document_duplicates,
            "removed_cross_cluster_short_clusters": removed_cross_cluster_short_clusters,
            "excluded_source_rows": len({
                item["source_example_id"]
                for item in exclusions
                if item["kind"] == "row"
            }),
            "excluded_row_reasons": dict(sorted(excluded_row_reasons.items())),
            "excluded_documents": sum(excluded_document_reasons.values()),
            "excluded_document_reasons": dict(sorted(excluded_document_reasons.items())),
        },
        "preparation_exclusion_log": {
            "status": "written",
            "path": str(exclusion_path),
            "records": len(exclusions),
        },
        "splits": {
            split: str(output_dir / f"{split}.jsonl")
            for split in ("train", "validation", "test")
        },
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/multinews"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--near-threshold", type=float, default=0.90)
    args = parser.parse_args()
    if not 0.0 <= args.near_threshold <= 1.0:
        parser.error("--near-threshold must be between 0 and 1.")
    manifest = prepare(
        args.source_dir, args.output_dir, args.seed, args.near_threshold
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
