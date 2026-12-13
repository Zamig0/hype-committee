"""
baseline.py
The control for the ablation study: ONE prompt, ONE LLM call, same input data.
If the five-agent committee can't beat this on real outcomes, it isn't worth
its extra cost -- evaluate.py measures exactly that.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from agents._common import product_block
from llm import LLMClient
from metrics import RunMetrics
from models import FlexibleStr, RawProductData
from prompts import BASELINE


class SinglePromptVerdict(BaseModel):
    confidence_score: int = Field(..., ge=0, le=100)
    rationale: FlexibleStr


class SinglePromptBaseline:
    SYSTEM_PROMPT = BASELINE

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def run(self, raw: RawProductData, meter: Optional[RunMetrics] = None) -> SinglePromptVerdict:
        user_content = (
            f"RAW PRODUCT DATA:\n{product_block(raw)}\n\n"
            "Evaluate this product and return your confidence_score and rationale."
        )
        return self.llm.structured_call(
            self.SYSTEM_PROMPT, user_content, SinglePromptVerdict, meter=meter, label="baseline"
        )
