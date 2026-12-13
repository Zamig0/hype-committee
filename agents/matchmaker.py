from __future__ import annotations

import logging
from typing import Optional

from agents._common import product_block
from llm import LLMClient, fetch_image_as_base64
from metrics import RunMetrics
from models import AIContentFeasibility, RawProductData
from prompts import MATCHMAKER

logger = logging.getLogger("hype_committee")


class AIMatchmakerAgent:
    """Technical feasibility: can AI generators render this product reliably?"""

    SYSTEM_PROMPT = MATCHMAKER

    # Rough, name-based guess at vision support. Override with force_vision=True
    # if your model supports images but isn't matched here.
    _VISION_MODEL_HINTS = (
        "vision", "vl", "llava", "gpt-4o", "gpt-4-turbo", "claude", "gemini", "gemma3", "gemma4", "gemma-3", "gemma-4",
    )

    def __init__(self, llm: LLMClient, force_vision: Optional[bool] = None):
        self.llm = llm
        if force_vision is not None:
            self._vision_capable = force_vision
        else:
            model_name = getattr(llm, "model", "").lower()
            self._vision_capable = any(h in model_name for h in self._VISION_MODEL_HINTS)
            if not self._vision_capable:
                logger.info(
                    "Model '%s' does not look vision-capable (guessed from its name) -- "
                    "skipping image analysis. Use AIMatchmakerAgent(llm, force_vision=True) "
                    "if it does support images.",
                    model_name,
                )

    def run(self, raw: RawProductData, meter: Optional[RunMetrics] = None) -> AIContentFeasibility:
        user_content = (
            f"RAW PRODUCT DATA:\n{product_block(raw)}\n\n"
            "Assess how feasible it is for current AI image/video generators "
            "to consistently depict an AI persona using this product."
        )

        # Look at the real photo when the model can; otherwise (or if the image
        # call fails) fall back to text-only reasoning.
        if self._vision_capable and raw.image_urls:
            image_data = fetch_image_as_base64(raw.image_urls[0])
            if image_data:
                b64, media_type = image_data
                image_user_content = (
                    "Attached is the ACTUAL product photo. Look at it directly "
                    "-- do not rely only on the text description below.\n\n" + user_content
                )
                try:
                    return self.llm.structured_call_with_image(
                        self.SYSTEM_PROMPT, image_user_content, b64, media_type,
                        AIContentFeasibility, meter=meter, label="matchmaker",
                    )
                except Exception as e:
                    logger.warning(
                        "Image analysis failed, falling back to text (%s): %s",
                        raw.product_name, e,
                    )

        return self.llm.structured_call(
            self.SYSTEM_PROMPT, user_content, AIContentFeasibility,
            meter=meter, label="matchmaker",
        )
