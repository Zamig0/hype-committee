from __future__ import annotations

from typing import Optional

from agents._common import product_block
from llm import LLMClient
from metrics import RunMetrics
from models import HypeForecast, RawProductData
from prompts import FORECASTER


class HypeForecasterAgent:
    """The advocate: makes the strongest honest case for virality."""

    SYSTEM_PROMPT = FORECASTER

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(
        self, raw: RawProductData, trend_brief: str, meter: Optional[RunMetrics] = None
    ) -> HypeForecast:
        user_content = (
            f"TREND BRIEF:\n{trend_brief}\n\n"
            f"RAW PRODUCT DATA:\n{product_block(raw)}\n\n"
            "Make your case for this product's hype/virality potential."
        )
        return self.llm.structured_call(
            self.SYSTEM_PROMPT, user_content, HypeForecast, meter=meter, label="forecaster"
        )
