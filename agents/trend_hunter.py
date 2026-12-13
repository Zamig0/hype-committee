from __future__ import annotations

from typing import Optional

from agents._common import product_block
from config import get_config
from llm import LLMClient
from metrics import RunMetrics
from models import RawProductData
from prompts import TREND_HUNTER


class TrendHunterAgent:
    """Normalizes raw scraped data into a short factual brief (no opinions)."""

    SYSTEM_PROMPT = TREND_HUNTER

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def enrich(self, raw: RawProductData, meter: Optional[RunMetrics] = None) -> str:
        user_content = (
            "Normalize and summarize this raw scraped product data "
            "into a short factual brief (5-8 sentences):\n\n"
            + product_block(raw)
        )
        return self.llm.text_call(
            self.SYSTEM_PROMPT,
            user_content,
            max_tokens=get_config().trend_brief_max_tokens,
            meter=meter,
            label="trend_hunter",
        )
