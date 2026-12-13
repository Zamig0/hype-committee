import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import history  # noqa: E402
from config import get_config  # noqa: E402
from llm import LLMClient, Reply  # noqa: E402
from models import RawProductData  # noqa: E402

CANNED = {
    "HypeForecast": {
        "aesthetic_appeal": "Glowing and photogenic.",
        "emotional_triggers": ["novelty", "satisfaction"],
        "relevant_subcultures": ["#cleangirl"],
        "impulse_buy_rationale": "Instant visual payoff.",
        "virality_score": 80,
    },
    "RealistReport": {
        "logistical_risks": ["slow shipping"],
        "quality_concerns": ["battery"],
        "market_saturation_assessment": "moderate",
        "estimated_return_rate_risk": "low",
        "brand_risk_score": 30,
    },
    "AIContentFeasibility": {
        "verdict": "easy",
        "reasoning": "No moving parts.",
        "has_complex_mechanical_parts": False,
        "has_specific_logos_or_text": False,
        "is_apparel_or_silhouette_based": False,
        "generation_difficulty_score": 15,
        "recommended_generation_approach": "img2video",
    },
    "CommitteeVerdict": {
        "product_name": "paraphrased name",
        "category": "paraphrased category",
        "hype_potential_analysis": "Strong.",
        "ai_content_feasibility": "Easy.",
        "red_flags": ["saturation"],
        "marketing_angles": [
            {"platform": "tiktok", "ai_video_prompt": "A persona turns on the lamp.",
             "persona_suggestion": "cozy creator"}
        ],
        "confidence_score": 85,
    },
}


class FakeLLM(LLMClient):
    """Scripted LLM: returns canned structured answers, counts calls, reports
    fixed token usage. `fail_schemas` makes the first N calls for a schema
    return unusable output (to exercise retries)."""

    def __init__(self, fail_first=None):
        super().__init__(model="fake-model")
        self.calls = []
        self.contents = []   # every user message sent, in order
        self._fail_left = dict(fail_first or {})

    def _send(self, system_prompt, content, schema_model, image=None):
        name = schema_model.__name__
        self.calls.append(name)
        self.contents.append(content)
        if self._fail_left.get(name, 0) > 0:
            self._fail_left[name] -= 1
            return Reply(text="not json at all", input_tokens=100, output_tokens=20)
        return Reply(data=CANNED[name], input_tokens=100, output_tokens=50)

    def _send_text(self, system_prompt, content, max_tokens):
        self.calls.append("text")
        self.contents.append(content)
        return Reply(text="A short factual brief.", input_tokens=60, output_tokens=30)


def make_raw(name="Test Lamp", **kw) -> RawProductData:
    base = dict(
        product_name=name, source_platform="aliexpress", category="Home Decor",
        description="A lamp.", price_usd=6.1, notes="https://example.com/x",
    )
    base.update(kw)
    return RawProductData(**base)


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def raw():
    return make_raw()


@pytest.fixture
def tmp_db(tmp_path):
    history.set_db_path(tmp_path / "history.db")
    history.init_db()
    yield tmp_path / "history.db"
    history.set_db_path(None)


@pytest.fixture
def demo_env(tmp_path, monkeypatch):
    """Redirect every output path to tmp so a demo run touches nothing real."""
    monkeypatch.setenv("HYPE_DASHBOARD_PATH", str(tmp_path / "products.json"))
    monkeypatch.setenv("HYPE_DEMO_DB_PATH", str(tmp_path / "demo.db"))
    monkeypatch.setenv("HYPE_DB_PATH", str(tmp_path / "real.db"))
    get_config.cache_clear()
    yield tmp_path
    history.set_db_path(None)
    get_config.cache_clear()
