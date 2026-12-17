import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from agents.faithful_generator.backbone import PretrainedBackendUnavailable
from agents.faithful_generator.agent import FaithfulGeneratorAgent
from agents.faithful_generator.evidence_decoder import attribute_sentences


def test_extractive_fallback_generates_evidence_only_text():
    class UnavailableBackbone:
        def generate(self, *_args, **_kwargs):
            raise PretrainedBackendUnavailable("backend disabled for fallback test")

    evidence = [{"sentence_id": "d:s0", "document_id": "d", "source": "Daily",
                 "date": "2024-01-01", "text": "The council approved the budget."}]
    aggregated = {"fused_evidence": {"items": evidence}, "contradiction_candidates": []}
    output = FaithfulGeneratorAgent(backbone=UnavailableBackbone()).generate(aggregated)
    assert output["summary"] == "The council approved the budget."
    assert output["generation_mode"] == "extractive_fallback_not_abstractive"
    assert output["fallback_reason"]
    assert output["rl_trained"] is False
    assert output["attributions"][0]["evidence"][0]["sentence_id"] == "d:s0"


def test_unsupported_claim_is_exposed():
    evidence = [{"sentence_id": "d:s0", "document_id": "d", "text": "Council approves budget."}]
    results = attribute_sentences("The moon is made of cheese.", evidence)
    assert results[0]["supported"] is False


def test_generation_errors_are_not_hidden_by_extractive_fallback():
    class BrokenBackbone:
        def generate(self, *args, **kwargs):
            raise ValueError("input length is invalid")

    evidence = [{"sentence_id": "d:s0", "document_id": "d", "text": "A factual sentence."}]
    aggregated = {"fused_evidence": {"items": evidence}}
    with pytest.raises(ValueError, match="input length"):
        FaithfulGeneratorAgent(backbone=BrokenBackbone()).generate(aggregated)


def test_injected_pretrained_adapter_is_used_without_fallback():
    class TestBackbone:
        model_name = "test-seq2seq"

        def generate(self, context, **kwargs):
            assert "A factual sentence." in context
            return "A factual sentence."

    evidence = [{"sentence_id": "d:s0", "document_id": "d", "text": "A factual sentence."}]
    output = FaithfulGeneratorAgent(backbone=TestBackbone()).generate(
        {"fused_evidence": {"items": evidence}}
    )
    assert output["generation_mode"] == "pretrained_abstractive"
    assert output["model_name"] == "test-seq2seq"
