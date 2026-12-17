"""Sequential execution and trace collection for A1 -> A2 -> A3."""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from agents.cross_document.agent import CrossDocumentAggregationAgent
from agents.faithful_generator.agent import FaithfulGeneratorAgent
from agents.faithful_generator.generation import GenerationConfig
from agents.hamilton_packing.agent import HamiltonPackingAgent
from agents.hamilton_packing.encoder import HashingSentenceEncoder, PretrainedSentenceEncoder
from agents.reward_interface import DEFAULT_REWARDS
from agents.hamilton_packing.selection_policy import GreedyBudgetPolicy
from agents.faithful_generator.backbone import hardware_info
from coordination.schemas import validate_example
from utils.checkpoint import save_run_manifest
from utils.configuration import load_yaml
from utils.logging import configure_logging


def build_orchestrator(config: Mapping[str, Any], logger: logging.Logger | None = None) -> "MARLOrchestrator":
    model = config.get("model", {})
    encoder_cfg = model.get("sentence_encoder", {})
    if encoder_cfg.get("type", "hashing") == "pretrained":
        encoder = PretrainedSentenceEncoder(
            encoder_cfg.get("name", "sentence-transformers/all-MiniLM-L6-v2"),
            device=encoder_cfg.get("device"),
        )
    else:
        encoder = HashingSentenceEncoder(int(encoder_cfg.get("dimensions", 384)))
    a1_cfg = config.get("agent_a1", {})
    a2_cfg = config.get("agent_a2", {})
    a3_cfg = config.get("agent_a3", {})
    generation_cfg = GenerationConfig(
        model_name=a3_cfg.get("model_name", model.get("generator_model", "facebook/bart-large-cnn")),
        max_input_tokens=int(a3_cfg.get("max_input_tokens", 1024)),
        max_output_tokens=int(a3_cfg.get("max_output_tokens", 160)),
        min_output_tokens=int(a3_cfg.get("min_output_tokens", 30)),
        num_beams=int(a3_cfg.get("num_beams", 4)),
        do_sample=bool(a3_cfg.get("do_sample", False)),
        seed=int(config.get("seed", 0)),
        device=a3_cfg.get("device", "auto"),
        mixed_precision=bool(a3_cfg.get("mixed_precision", True)),
    )
    packer = HamiltonPackingAgent(
        token_budget=int(a1_cfg.get("token_budget", 768)),
        encoder=encoder,
        policy=GreedyBudgetPolicy(float(a1_cfg.get("source_diversity_bonus", 0.12))),
        redundancy_threshold=float(a1_cfg.get("redundancy_threshold", 0.92)),
    )
    aggregator = CrossDocumentAggregationAgent(
        encoder=encoder,
        attention_temperature=float(a2_cfg.get("attention_temperature", 1.0)),
    )
    generator = FaithfulGeneratorAgent(
        config=generation_cfg,
        allow_extractive_fallback=bool(a3_cfg.get("allow_extractive_fallback", True)),
    )
    return MARLOrchestrator(packer, aggregator, generator, logger=logger, configuration=dict(config))


def load_orchestrator(config_path: Path, log_path: Path | None = None) -> "MARLOrchestrator":
    config = load_yaml(config_path)
    for key, filename in (("agent_a1", "agent_a1.yaml"),
                          ("agent_a2", "agent_a2.yaml"),
                          ("agent_a3", "agent_a3.yaml")):
        sibling = config_path.parent / filename
        if sibling.exists():
            config[key] = load_yaml(sibling)
    return build_orchestrator(config, configure_logging(log_path=log_path))


class MARLOrchestrator:
    def __init__(self, packer: HamiltonPackingAgent,
                 aggregator: CrossDocumentAggregationAgent,
                 generator: FaithfulGeneratorAgent,
                 logger: logging.Logger | None = None,
                 configuration: Mapping[str, Any] | None = None) -> None:
        self.packer, self.aggregator, self.generator = packer, aggregator, generator
        self.logger = logger or logging.getLogger("marl_mds")
        self.configuration = dict(configuration or {})

    def run(self, value: Mapping[str, Any]) -> dict[str, Any]:
        example = validate_example(value)
        document_values = [document.as_dict() for document in example.documents]
        timings: dict[str, float] = {}
        started = time.perf_counter()
        try:
            step = time.perf_counter()
            packed = self.packer.pack(document_values)
            packed["cluster_ground_truth"] = example.cluster_ground_truth
            timings["a1_packing_seconds"] = time.perf_counter() - step
            self.logger.info(
                "A1 example=%s candidates=%d selected=%d tokens=%d/%d",
                example.example_id, packed["candidate_count"], packed["selected_count"],
                packed["token_count"], packed["token_budget"],
            )
            if not packed["selected_sentences"]:
                raise ValueError(f"Example {example.example_id} produced no selectable evidence.")
            step = time.perf_counter()
            aggregated = self.aggregator.aggregate(packed)
            timings["a2_aggregation_seconds"] = time.perf_counter() - step
            self.logger.info(
                "A2 example=%s documents=%d evidence=%d conflict_candidates=%d",
                example.example_id, aggregated["document_count"], aggregated["evidence_count"],
                len(aggregated["contradiction_candidates"]),
            )
            step = time.perf_counter()
            generated = self.generator.generate(aggregated)
            timings["a3_generation_seconds"] = time.perf_counter() - step
            self.logger.info(
                "A3 example=%s mode=%s summary_words=%d fallback=%s",
                example.example_id, generated["generation_mode"],
                len(generated["summary"].split()), generated.get("fallback_reason"),
            )
            reward_values = {}
            for reward in DEFAULT_REWARDS:
                reward_values[reward.name] = reward.compute(
                    generated["summary"], example.reference_summary,
                    aggregated["fused_evidence"]["items"],
                )
            timings["total_seconds"] = time.perf_counter() - started
            result = {
                "example_id": example.example_id,
                "cluster_id": example.cluster_id,
                "cluster_ground_truth": example.cluster_ground_truth,
                "mds_evaluation_valid": example.cluster_ground_truth and len(example.documents) > 1,
                "document_count": len(example.documents),
                "packed_evidence": packed,
                "aggregation": aggregated,
                "generation": generated,
                "reward_components": reward_values,
                "timings": timings,
                "runtime": {
                    "hardware": hardware_info(),
                    "model": (
                        self.generator.backbone.diagnostics()
                        if self.generator.backbone is not None
                        and hasattr(self.generator.backbone, "diagnostics")
                        else {
                            "model_name": None,
                            "parameter_count": None,
                            "max_input_tokens": self.generator.config.max_input_tokens,
                            "generation_mode": generated["generation_mode"],
                        }
                    ),
                },
                "rl_trained": False,
            }
            self.logger.info(
                "Completed example=%s docs=%d evidence=%d mode=%s elapsed=%.3fs",
                example.example_id, len(example.documents), packed["selected_count"],
                generated["generation_mode"], timings["total_seconds"],
            )
            return result
        except Exception:
            self.logger.exception("Pipeline failed for example=%s", example.example_id)
            raise

    def save_manifest(self, path: Path, configuration: Mapping[str, Any],
                      results: Sequence[Mapping[str, Any]]) -> None:
        modes = sorted({str(item["generation"]["generation_mode"]) for item in results})
        save_run_manifest(path, configuration, {
            "examples": len(results), "generation_modes": modes, "rl_trained": False,
            "mds_gold_clusters_available": False,
        })
