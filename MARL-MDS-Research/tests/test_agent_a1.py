import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from agents.hamilton_packing.agent import HamiltonPackingAgent
from agents.hamilton_packing.agent import split_sentences


def test_packer_respects_token_budget_and_preserves_provenance():
    packer = HamiltonPackingAgent(token_budget=12)
    result = packer.pack([
        {"document_id": "doc-a", "source": "Paper A", "date": "2024-01-01",
         "text": "The council approved a budget of $25 million. The decision starts Monday."},
        {"document_id": "doc-b", "source": "Paper B", "date": "2024-01-02",
         "text": "Officials said the council approved a budget of $25 million."},
    ])
    assert result["token_count"] <= 12
    assert result["selected_count"] > 0
    assert result["candidate_token_count"] >= result["token_count"]
    assert result["tokens_saved"] == (
        result["candidate_token_count"] - result["token_count"]
    )
    assert result["compression_ratio"] == pytest.approx(
        result["token_count"] / result["candidate_token_count"]
    )
    for selected in result["selected_sentences"]:
        assert selected["document_id"] in {"doc-a", "doc-b"}
        assert selected["sentence_id"].startswith(selected["document_id"] + ":s")
        assert selected["source"] in {"Paper A", "Paper B"}


def test_packer_rejects_missing_document_id():
    with pytest.raises(ValueError, match="document_id"):
        HamiltonPackingAgent().pack([{"text": "Body text."}])


def test_packer_empty_document_returns_empty_output():
    assert HamiltonPackingAgent().pack([])["selected_sentences"] == []


def test_unselected_sentences_have_explicit_exclusion_reasons():
    result = HamiltonPackingAgent(token_budget=2).pack([
        {"document_id": "d", "text": "A sufficiently long sentence with many words."}
    ])
    assert result["selected_count"] == 0
    assert result["excluded_candidates"][0]["reason"] == "sentence_exceeds_token_budget"


def test_sentence_segmentation_preserves_numbered_abbreviation():
    assert split_sentences("Platform no. 5 was busy. Officials responded.") == [
        "Platform no. 5 was busy.", "Officials responded."
    ]
