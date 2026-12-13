import pytest

from agents import AIMatchmakerAgent
from conftest import FakeLLM, make_raw
from orchestrator import HypeDropshippingCommittee


def test_full_pipeline_with_mock_llm(raw):
    llm = FakeLLM()
    result = HypeDropshippingCommittee(llm=llm).evaluate_product(raw)

    v = result.verdict
    assert v.confidence_score == 85
    # ground truth identity overrides whatever the model paraphrased
    assert v.product_name == raw.product_name and v.category == raw.category
    # sub-scores come from the three agents, not from the judge's text
    assert v.component_scores == {"virality": 80, "brand_risk": 30, "ai_generation_difficulty": 15}
    assert result.trend_brief == "A short factual brief."
    assert result.raw is raw and result.from_cache is False


def test_pipeline_makes_exactly_five_calls_and_meters_them(raw):
    llm = FakeLLM()
    result = HypeDropshippingCommittee(llm=llm).evaluate_product(raw)
    assert sorted(llm.calls) == sorted(
        ["text", "HypeForecast", "RealistReport", "AIContentFeasibility", "CommitteeVerdict"]
    )
    m = result.metrics
    assert m["calls"] == 5 and m["failed_attempts"] == 0
    assert set(m["by_agent"]) == {"trend_hunter", "forecaster", "realist", "matchmaker", "judge"}
    assert m["total_tokens"] == 60 + 30 + 4 * 150
    assert m["wall_time_s"] is not None


def test_schema_retry_is_visible_in_metrics(raw):
    llm = FakeLLM(fail_first={"RealistReport": 1})
    m = HypeDropshippingCommittee(llm=llm).evaluate_product(raw).metrics
    assert m["calls"] == 6 and m["failed_attempts"] == 1 and m["by_agent"]["realist"]["calls"] == 2


def test_batch_skips_failing_products_and_keeps_the_rest():
    class Picky(FakeLLM):
        def _send(self, system_prompt, content, schema_model, image=None):
            if "Broken" in content:
                raise ConnectionError("provider down")
            return super()._send(system_prompt, content, schema_model, image)

    committee = HypeDropshippingCommittee(llm=Picky())
    results = committee.evaluate_batch([make_raw("Good A"), make_raw("Broken"), make_raw("Good B")])
    assert sorted(r.verdict.product_name for r in results) == ["Good A", "Good B"]


@pytest.mark.parametrize("model, expected", [
    ("llama3.1", False), ("llama3.2-vision", True), ("qwen2.5-vl", True), ("qwen2.5vl:latest", True),
    ("claude-sonnet-4-6", True), ("gemini-flash", True), ("gemma4", True), ("gemma-4-26b-a4b-it", True), ("qwen2.5:7b", False),
])
def test_vision_capability_is_guessed_from_model_name(model, expected):
    llm = FakeLLM()
    llm.model = model
    assert AIMatchmakerAgent(llm)._vision_capable is expected
    assert AIMatchmakerAgent(llm, force_vision=True)._vision_capable is True


def test_judge_output_missing_fields_that_we_fill_ourselves(raw):
    """Seen with gemma4: the Judge omitted `category` and each angle's `platform`.
    Identity fields come from the input data, and platform defaults to tiktok."""

    class Sloppy(FakeLLM):
        def _send(self, system_prompt, content, schema_model, image=None):
            reply = super()._send(system_prompt, content, schema_model, image)
            if schema_model.__name__ == "CommitteeVerdict":
                data = {k: v for k, v in reply.data.items() if k not in ("product_name", "category")}
                data["marketing_angles"] = [
                    {"ai_video_prompt": "a prompt", "persona_suggestion": "a persona"}
                ]
                reply.data = data
            return reply

    result = HypeDropshippingCommittee(llm=Sloppy()).evaluate_product(raw)
    assert result.verdict.product_name == raw.product_name
    assert result.verdict.category == raw.category
    assert result.verdict.marketing_angles[0].platform == "tiktok"
    assert result.metrics["failed_attempts"] == 0


def test_every_agent_is_told_what_the_price_field_means(raw):
    """A live run produced a false 'fatal margin' red flag because the model read the supplier
    cost as a retail price. Every agent that sees the raw data must get the clarification."""
    llm = FakeLLM()
    HypeDropshippingCommittee(llm=llm).evaluate_product(raw)

    with_raw = [c for c in llm.contents if "RAW PRODUCT DATA" in c or "raw scraped product data" in c]
    assert len(with_raw) == 4                      # trend hunter, forecaster, realist, matchmaker
    for content in with_raw:
        assert "NOT a retail price" in content
        assert "rule-of-thumb calculator" in content     # margin estimate from margin.py


def test_data_notes_skip_the_margin_line_when_there_is_no_price():
    from agents._common import data_notes

    text = data_notes(make_raw(price_usd=None))
    assert "NOT a retail price" in text and "calculator" not in text
