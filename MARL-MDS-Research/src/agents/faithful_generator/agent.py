"""A3 summary generation with explicit evidence links and non-trained policy API."""
from __future__ import annotations

from typing import Any, Mapping

from .backbone import PretrainedBackendUnavailable, TransformersSummarizerBackbone
from .context_adapter import build_evidence_context
from .evidence_decoder import EvidenceOnlyDecoder, attribute_sentences
from .generation import GenerationConfig


class FaithfulGeneratorAgent:
    def __init__(self, backbone: Any | None = None,
                 config: GenerationConfig | None = None,
                 allow_extractive_fallback: bool = True) -> None:
        self.config = config or GenerationConfig()
        self.backbone = backbone
        self.allow_extractive_fallback = allow_extractive_fallback

    def _ensure_backbone(self) -> Any:
        if self.backbone is None:
            self.backbone = TransformersSummarizerBackbone(
                self.config.model_name, device=self.config.device,
                max_input_tokens=self.config.max_input_tokens,
                mixed_precision=self.config.mixed_precision,
            )
        return self.backbone

    def generate(self, aggregated: Mapping[str, Any]) -> dict[str, Any]:
        fused = aggregated.get("fused_evidence", {})
        evidence = fused.get("items", [])
        if not evidence:
            raise ValueError("A3 requires non-empty fused evidence.")
        context = build_evidence_context(aggregated)
        mode = "pretrained_abstractive"
        try:
            backbone = self._ensure_backbone()
            summary = backbone.generate(
                context,
                max_output_tokens=self.config.max_output_tokens,
                min_output_tokens=self.config.min_output_tokens,
                num_beams=self.config.num_beams,
                do_sample=self.config.do_sample,
                seed=self.config.seed,
            )
        except PretrainedBackendUnavailable as exc:
            if not self.allow_extractive_fallback:
                raise
            summary = EvidenceOnlyDecoder().generate(
                evidence, max_output_words=self.config.max_output_tokens
            )
            mode = "extractive_fallback_not_abstractive"
            fallback_reason = str(exc)
        else:
            fallback_reason = None
        if not summary.strip():
            raise RuntimeError("The generator returned an empty summary.")
        attributions = attribute_sentences(summary, evidence)
        return {
            "summary": summary,
            "generation_mode": mode,
            "fallback_reason": fallback_reason,
            "model_name": getattr(self.backbone, "model_name", None),
            "attributions": attributions,
            "unattributed_claims": [item["claim"] for item in attributions if not item["supported"]],
            "evidence_sentence_ids": [item["sentence_id"] for item in evidence],
            "rl_policy_ready": True,
            "rl_trained": False,
        }
