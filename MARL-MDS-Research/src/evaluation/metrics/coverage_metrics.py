"""Entity, key-fact and numerical-fact coverage using normalized exact terms."""
from __future__ import annotations

import re
from typing import Iterable


def normalized_terms(text: str) -> set[str]:
    return {term for term in re.findall(r"[a-z0-9]+", str(text).casefold()) if len(term) > 2}


def entity_coverage(prediction: str, source: str) -> float:
    """Return content-word overlap, not NER-based entity coverage.

    Requires source and prediction text. This lexical proxy cannot resolve aliases,
    entity boundaries or factual correctness.
    """
    source_terms = normalized_terms(source)
    if not source_terms:
        return 0.0
    return len(source_terms & normalized_terms(prediction)) / len(source_terms)


def key_fact_coverage(prediction: str, reference: str) -> float:
    reference_terms = normalized_terms(reference)
    if not reference_terms:
        return 0.0
    return len(reference_terms & normalized_terms(prediction)) / len(reference_terms)


def numerical_fact_preservation(prediction: str, source: str) -> float:
    """Fraction of distinct source number strings repeated exactly in prediction.

    This does not classify importance, normalize formats, or detect incorrect
    numeric relations.
    """
    numbers = set(re.findall(r"(?<!\w)(?:\d+(?:[,.]\d+)*)%?(?!\w)", str(source)))
    if not numbers:
        return 1.0
    predicted = set(re.findall(r"(?<!\w)(?:\d+(?:[,.]\d+)*)%?(?!\w)", str(prediction)))
    return len(numbers & predicted) / len(numbers)


def source_diversity(source_documents: Iterable[str], prediction: str) -> float:
    """Fraction of documents with at least one lexical overlap with the summary.

    This is document representation, not newspaper/source metadata diversity.
    """
    documents = [document for document in source_documents if str(document).strip()]
    if not documents:
        return 0.0
    terms = normalized_terms(prediction)
    represented = sum(bool(normalized_terms(document) & terms) for document in documents)
    return represented / len(documents)


def event_coverage(prediction: str, reference: str) -> float:
    """Reference-word coverage proxy; this is not event-level annotation.

    A valid event-coverage score requires labeled event facts, which are absent from
    the NewsSumm release.
    """
    return key_fact_coverage(prediction, reference)
