import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from agents.cross_document.agent import CrossDocumentAggregationAgent
from agents.cross_document.contradiction import contradiction_candidates
from agents.cross_document.cross_attention import cross_document_attention
from agents.cross_document.entity_alignment import extract_entities_and_facts


def test_cross_document_attention_only_attends_other_documents():
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    contextual, attention = cross_document_attention(embeddings, ["a", "b"])
    assert attention[0, 1] == pytest.approx(1.0)
    assert attention[1, 0] == pytest.approx(1.0)
    assert np.allclose(contextual, embeddings[::-1])


def test_single_document_attention_is_identity():
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    contextual, attention = cross_document_attention(embeddings, ["a", "a"])
    assert np.allclose(attention, np.eye(2))
    assert np.allclose(contextual, embeddings)


def test_conflicting_values_are_flagged_and_not_resolved():
    evidence = [
        {"document_id": "a", "sentence_id": "a:s0", "source": "One", "date": "2024-01-01",
         "text": "City Hall reported 10 deaths."},
        {"document_id": "b", "sentence_id": "b:s0", "source": "Two", "date": "2024-01-01",
         "text": "City Hall reported 20 deaths."},
    ]
    candidates = contradiction_candidates(evidence)
    assert candidates
    assert candidates[0]["classification"] == "possible_conflict"
    assert candidates[0]["resolved"] is False


def test_date_difference_is_not_called_a_confirmed_contradiction():
    evidence = [
        {"document_id": "a", "sentence_id": "a:s0", "date": "2024-01-01",
         "text": "City Hall reported 10 deaths."},
        {"document_id": "b", "sentence_id": "b:s0", "date": "2024-01-05",
         "text": "City Hall reported 20 deaths."},
    ]
    assert contradiction_candidates(evidence)[0]["classification"] == "temporal_change_candidate"


def test_unrelated_numbers_for_same_entity_are_not_conflict_candidates():
    evidence = [
        {"document_id": "a", "sentence_id": "a:s0", "text": "City Hall met 10 officials."},
        {"document_id": "b", "sentence_id": "b:s0", "text": "City Hall spent 20 million dollars."},
    ]
    assert contradiction_candidates(evidence) == []


def test_entity_and_fact_mentions_keep_source_provenance():
    mentions = extract_entities_and_facts([{
        "document_id": "d", "sentence_id": "d:s0", "source": "Gazette",
        "date": "2024-01-01", "text": "Mira Sen reported 25 percent growth.",
    }])
    entity = next(item for item in mentions["entities"] if item["normalized"] == "mira sen")
    assert entity["mentions"][0]["source"] == "Gazette"
    assert any(fact["value"] == "25 percent" for fact in mentions["facts"])
