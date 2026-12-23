import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from coordination.orchestrator import build_orchestrator


def test_three_agents_run_sequentially_without_inventing_clusters():
    pipeline = build_orchestrator({
        "seed": 1,
        "model": {"sentence_encoder": {"type": "hashing", "dimensions": 64}},
        "agent_a1": {"token_budget": 128},
        "agent_a2": {},
        "agent_a3": {"allow_extractive_fallback": True, "max_output_tokens": 64},
    })
    result = pipeline.run({
        "example_id": "article-1",
        "cluster_id": None,
        "documents": [{
            "document_id": "doc-1", "source": "Gazette", "date": "2024-01-02",
            "headline": "Council approves budget",
            "text": "The city council approved a $20 million budget on Tuesday. Officials said the money will fund public transport.",
        }],
        "reference_summary": "City council approves budget for public transport.",
        "split": "train",
    })
    assert result["generation"]["summary"]
    assert result["cluster_id"] is None
    assert result["mds_evaluation_valid"] is False
    assert result["rl_trained"] is False
    assert result["packed_evidence"]["token_count"] <= 128
    assert result["generation"]["evidence_sentence_ids"]
    assert result["reward_components"]["rouge_l"] is not None


def test_multi_document_interface_does_not_assert_gold_cluster():
    pipeline = build_orchestrator({
        "model": {"sentence_encoder": {"type": "hashing", "dimensions": 64}},
        "agent_a1": {"token_budget": 128},
    })
    result = pipeline.run({
        "example_id": "interface-test",
        "cluster_id": None,
        "documents": [
            {"document_id": "doc-a", "source": "A", "date": "2024-01-01",
             "text": "City officials approved the transit budget."},
            {"document_id": "doc-b", "source": "B", "date": "2024-01-02",
             "text": "Officials said the transit budget received approval."},
        ],
    })
    assert result["document_count"] == 2
    assert result["aggregation"]["document_count"] == 2
    evidence = result["aggregation"]["fused_evidence"]["items"]
    attention = np.asarray(result["aggregation"]["attention_matrix"])
    assert len(evidence) >= 2
    assert attention.shape == (len(evidence), len(evidence))
    assert np.isfinite(attention).all()
    assert {item["document_id"] for item in evidence} == {"doc-a", "doc-b"}
    assert result["cluster_id"] is None
    assert result["mds_evaluation_valid"] is False
