"""
replay.py
A fake LLM client that replays pre-written answers from demo/responses.json.

It plugs into the REAL pipeline (prompt building, schema validation, Judge
overrides, history, dashboard) -- only the model call is replaced -- so
`python main.py --demo` needs no API key, no network and no local model.

The recorded answers are hand-written sample data, NOT real model output.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional, Type, TypeVar

from pydantic import BaseModel

from llm import LLMClient
from metrics import RunMetrics

T = TypeVar("T", bound=BaseModel)

_SCHEMA_TO_KEY = {
    "HypeForecast": "forecast",
    "RealistReport": "realist",
    "AIContentFeasibility": "feasibility",
    "CommitteeVerdict": "verdict",
}


class ReplayLLMClient(LLMClient):
    def __init__(self, responses_path: Path):
        super().__init__(model="replay")
        data = json.loads(Path(responses_path).read_text(encoding="utf-8"))
        self._responses: Dict[str, dict] = data["products"]
        # Longest names first so a name that contains another still matches correctly.
        self._names = sorted(self._responses, key=len, reverse=True)

    def _product_in(self, text: str) -> dict:
        for name in self._names:
            if name in text:
                return self._responses[name]
        raise KeyError("Replay client: no recorded product found in the prompt.")

    def structured_call(
        self,
        system_prompt: str,
        user_content: str,
        schema_model: Type[T],
        *,
        meter: Optional[RunMetrics] = None,
        label: str = "",
    ) -> T:
        start = time.perf_counter()
        key = _SCHEMA_TO_KEY[schema_model.__name__]
        parsed = schema_model.model_validate(self._product_in(user_content)[key])
        if meter:
            meter.record(label, self.model, None, None, time.perf_counter() - start, True)
        return parsed

    def structured_call_with_image(self, system_prompt, user_text, image_base64,
                                   image_media_type, schema_model, *, meter=None, label=""):
        return self.structured_call(system_prompt, user_text, schema_model, meter=meter, label=label)

    def text_call(self, system_prompt, user_content, max_tokens=None, *, meter=None, label=""):
        start = time.perf_counter()
        brief = self._product_in(user_content)["trend_brief"]
        if meter:
            meter.record(label, self.model, None, None, time.perf_counter() - start, True)
        return brief
