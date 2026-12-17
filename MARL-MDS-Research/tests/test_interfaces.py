import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from coordination.schemas import validate_example
from agents.reward_interface import ScaleNormalizer, RougeLReward


def test_schema_requires_documents_and_preserves_null_cluster():
    example = validate_example({
        "example_id": "x", "cluster_id": None,
        "documents": [{"document_id": "d", "text": "Text.", "source": "Paper"}],
    })
    assert example.cluster_id is None
    assert example.cluster_ground_truth is False


def test_schema_rejects_empty_text():
    with pytest.raises(ValueError, match="non-empty text"):
        validate_example({"example_id": "x", "documents": [{"document_id": "d", "text": " "}]})


def test_schema_rejects_duplicate_document_identifiers():
    document = {"document_id": "d", "text": "Text."}
    with pytest.raises(ValueError, match="unique"):
        validate_example({"example_id": "x", "documents": [document, document]})


def test_reward_component_ranges_and_missing_reference():
    assert RougeLReward().compute("some summary", "some summary", []) == pytest.approx(1.0)
    assert RougeLReward().compute("summary", None, []) is None
    assert ScaleNormalizer(0, 1).normalize(0.5) == pytest.approx(0.5)
