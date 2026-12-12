from __future__ import annotations

from typing import Optional

from llm import LLMClient
from metrics import RunMetrics
from models import (
    AIContentFeasibility,
    CommitteeVerdict,
    HypeForecast,
    RawProductData,
    RealistReport,
)
from prompts import JUDGE


class JudgeAgent:
    """Weighs the three reports and produces the final verdict."""

    SYSTEM_PROMPT = JUDGE

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(
        self,
        raw: RawProductData,
        forecast: HypeForecast,
        realist: RealistReport,
        feasibility: AIContentFeasibility,
        meter: Optional[RunMetrics] = None,
    ) -> CommitteeVerdict:
        user_content = (
            f"PRODUCT: {raw.product_name} ({raw.category})\n\n"
            f"HYPE FORECASTER REPORT:\n{forecast.model_dump_json(indent=2)}\n\n"
            f"REALIST/SKEPTIC REPORT:\n{realist.model_dump_json(indent=2)}\n\n"
            f"AI-CONTENT MATCHMAKER REPORT:\n{feasibility.model_dump_json(indent=2)}\n\n"
            "Synthesize these into the final committee verdict."
        )
        verdict = self.llm.structured_call(
            self.SYSTEM_PROMPT, user_content, CommitteeVerdict, meter=meter, label="judge"
        )
        # Ground-truth identity and sub-scores never come from the model's paraphrase.
        verdict.product_name = raw.product_name
        verdict.category = raw.category
        verdict.component_scores = {
            "virality": forecast.virality_score,
            "brand_risk": realist.brand_risk_score,
            "ai_generation_difficulty": feasibility.generation_difficulty_score,
        }
        return verdict
