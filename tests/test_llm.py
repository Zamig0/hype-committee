import pytest
from pydantic import ValidationError

from conftest import FakeLLM
from llm import LLMClient, Reply, _strip_fences, _with_schema_retry
from metrics import RunMetrics
from models import HypeForecast, RealistReport


def test_retry_succeeds_after_transient_failure():
    attempts = []

    def flaky(content):
        attempts.append(content)
        if len(attempts) < 2:
            raise RuntimeError("bad output")
        return "ok"

    assert _with_schema_retry(flaky, "prompt", max_retries=2) == "ok"
    assert "SYSTEM CORRECTION" in attempts[1] and "SYSTEM CORRECTION" not in attempts[0]


def test_retry_gives_up_and_raises():
    def always_bad(content):
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError):
        _with_schema_retry(always_bad, "prompt", max_retries=1)


def test_unexpected_exceptions_are_not_swallowed():
    def boom(content):
        raise ConnectionError("network down")

    with pytest.raises(ConnectionError):
        _with_schema_retry(boom, "prompt", max_retries=2)


def test_strip_fences():
    assert _strip_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert _strip_fences('  {"a": 1}  ') == '{"a": 1}'


def test_parse_plain_json_text_fallback():
    reply = Reply(text='```json\n{"logistical_risks": [], "quality_concerns": [],'
                       ' "market_saturation_assessment": "m", "estimated_return_rate_risk": "low",'
                       ' "brand_risk_score": 10}\n```')
    assert LLMClient._parse(reply, RealistReport).brand_risk_score == 10


def test_parse_failures_raise_retryable_errors():
    with pytest.raises(RuntimeError):
        LLMClient._parse(Reply(text="garbage"), RealistReport)
    with pytest.raises(RuntimeError):
        LLMClient._parse(Reply(), RealistReport)
    with pytest.raises(ValidationError):
        LLMClient._parse(Reply(data={"virality_score": 5}), HypeForecast)


def test_metering_records_tokens_and_label():
    llm, meter = FakeLLM(), RunMetrics()
    llm.structured_call("sys", "user", HypeForecast, meter=meter, label="forecaster")
    s = meter.summary()
    assert s["calls"] == 1 and s["failed_attempts"] == 0
    assert (s["input_tokens"], s["output_tokens"], s["total_tokens"]) == (100, 50, 150)
    assert s["by_agent"]["forecaster"]["calls"] == 1


def test_failed_attempts_still_count_their_tokens():
    llm, meter = FakeLLM(fail_first={"HypeForecast": 1}), RunMetrics()
    result = llm.structured_call("sys", "user", HypeForecast, meter=meter, label="forecaster")
    assert result.virality_score == 80
    s = meter.summary()
    assert s["calls"] == 2 and s["failed_attempts"] == 1
    assert s["input_tokens"] == 200  # the failed attempt cost tokens too


def test_text_call_is_metered():
    llm, meter = FakeLLM(), RunMetrics()
    assert llm.text_call("sys", "user", meter=meter, label="gatekeeper") == "A short factual brief."
    assert meter.summary()["by_agent"]["gatekeeper"]["calls"] == 1


def test_cost_estimate_only_with_prices():
    llm, meter = FakeLLM(), RunMetrics()
    llm.structured_call("s", "u", HypeForecast, meter=meter, label="x")
    assert meter.summary()["est_cost_usd"] is None
    # 100 in + 50 out tokens at $10/$20 per million
    assert meter.summary(10.0, 20.0)["est_cost_usd"] == pytest.approx(0.002, abs=1e-4)
