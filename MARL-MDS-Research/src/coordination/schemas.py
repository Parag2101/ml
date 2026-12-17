"""Shared, validated messages exchanged between MARL-MDS agents."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class Document:
    document_id: str
    text: str
    source: str | None = None
    date: str | None = None
    headline: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Document":
        document_id, text = value.get("document_id"), value.get("text")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Each document requires a non-empty document_id.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Document {document_id!r} requires non-empty text.")
        return cls(
            document_id=document_id,
            text=text,
            source=value.get("source"),
            date=value.get("date"),
            headline=value.get("headline"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id, "text": self.text,
            "source": self.source, "date": self.date, "headline": self.headline,
        }


@dataclass(frozen=True)
class Example:
    example_id: str
    documents: tuple[Document, ...]
    reference_summary: str | None = None
    cluster_id: str | None = None
    split: str | None = None
    cluster_ground_truth: bool = False

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "Example":
        example_id = value.get("example_id")
        documents_value = value.get("documents")
        if not isinstance(example_id, str) or not example_id.strip():
            raise ValueError("Example requires a non-empty example_id.")
        if not isinstance(documents_value, Sequence) or isinstance(documents_value, (str, bytes)):
            raise ValueError("Example documents must be a sequence.")
        documents = tuple(Document.from_mapping(item) for item in documents_value)
        if not documents:
            raise ValueError("Example requires at least one document.")
        document_ids = [document.document_id for document in documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Document IDs must be unique within an example.")
        cluster_id = value.get("cluster_id")
        if cluster_id is not None and not isinstance(cluster_id, str):
            raise ValueError("cluster_id must be a string or null.")
        return cls(
            example_id=example_id, documents=documents,
            reference_summary=value.get("reference_summary"),
            cluster_id=cluster_id, split=value.get("split"),
            cluster_ground_truth=bool(value.get("cluster_ground_truth", False)),
        )


def validate_example(value: Mapping[str, Any]) -> Example:
    return Example.from_mapping(value)
