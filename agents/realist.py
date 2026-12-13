from __future__ import annotations

from typing import Optional

from agents._common import product_block
from llm import LLMClient
from metrics import RunMetrics
from models import RawProductData, RealistReport
from prompts import REALIST


class RealistAgent:
    """The skeptic: tries to kill the product before it wastes ad spend."""

    SYSTEM_PROMPT = REALIST

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(
        self, raw: RawProductData, trend_brief: str, meter: Optional[RunMetrics] = None
    ) -> RealistReport:
        user_content = (
            f"TREND BRIEF:\n{trend_brief}\n\n"
            f"RAW PRODUCT DATA:\n{product_block(raw)}\n\n"
            "Make your case against this product. Find every real risk you can."
        )
        return self.llm.structured_call(
            self.SYSTEM_PROMPT, user_content, RealistReport, meter=meter, label="realist"
        )
