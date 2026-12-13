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


# ---- Gemini backend (OpenAI-compatible endpoint) ----------------------------------------

def test_gemini_backend_needs_a_key_and_an_explicit_model(monkeypatch):
    from llm import make_llm

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        make_llm("gemini", model="some-flash-model")

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="--model"):
        make_llm("gemini")


def test_gemini_backend_is_configured_for_a_rate_limited_free_tier(monkeypatch):
    from llm import GEMINI_BASE_URL, make_llm

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    client = make_llm("gemini", model="some-flash-model")
    assert client.base_url == GEMINI_BASE_URL and client.api_key == "test-key"
    assert client.tool_choice == "auto" and client.max_retries >= 5


def _fake_openai_client(captured):
    from types import SimpleNamespace as NS

    def create(**kwargs):
        captured.update(kwargs)
        call = NS(function=NS(arguments='{"virality_score": 71, "aesthetic_appeal": "a", '
                                         '"emotional_triggers": [], "impulse_buy_rationale": "r"}'))
        return NS(usage=NS(prompt_tokens=11, completion_tokens=7),
                  choices=[NS(message=NS(tool_calls=[call], content=None))])

    return NS(chat=NS(completions=NS(create=create)))


def test_tool_choice_is_forced_for_local_servers_and_auto_for_gemini():
    from llm import OpenAICompatibleLLMClient

    local, auto = {}, {}
    a = OpenAICompatibleLLMClient(model="m")
    a._client = _fake_openai_client(local)
    b = OpenAICompatibleLLMClient(model="m", tool_choice="auto")
    b._client = _fake_openai_client(auto)

    meter = RunMetrics()
    result = a.structured_call("sys", "user", HypeForecast, meter=meter, label="x")
    b.structured_call("sys", "user", HypeForecast)

    assert result.virality_score == 71 and meter.summary()["total_tokens"] == 18
    assert local["tool_choice"]["function"]["name"] == "emit_hypeforecast"
    assert auto["tool_choice"] == "auto"


def test_provider_error_text_is_not_lost():
    """Gemini's error body can't be parsed by the OpenAI SDK, leaving only 'Error code: 400'.
    The client must surface the provider's own message instead."""
    from types import SimpleNamespace as NS

    from llm import LLMRequestError, OpenAICompatibleLLMClient

    class FakeBadRequest(Exception):
        response = NS(status_code=400, text='[{"error": {"message": "models/MODEL_ADI is not found"}}]')

    def boom(**kwargs):
        raise FakeBadRequest("Error code: 400")

    client = OpenAICompatibleLLMClient(model="MODEL_ADI")
    client._client = NS(chat=NS(completions=NS(create=boom)))

    with pytest.raises(LLMRequestError, match="MODEL_ADI is not found"):
        client.text_call("sys", "user")
    with pytest.raises(LLMRequestError, match="HTTP 400"):
        client.structured_call("sys", "user", HypeForecast)


# ---- reasoning text around the JSON answer (seen live with Gemma 4 on the Gemini API) -------

REALIST_JSON = (
    '{"logistical_risks": [], "quality_concerns": [], "market_saturation_assessment": "m",'
    ' "estimated_return_rate_risk": "low", "brand_risk_score": 42}'
)


@pytest.mark.parametrize("text", [
    "<thought>Product: lamp. Cost $6 {not json}. Let me think...</thought>\n" + REALIST_JSON,
    "<thought>thinking</thought>\n```json\n" + REALIST_JSON + "\n```",
    "Here is my analysis:\n" + REALIST_JSON + "\nHope this helps!",
    "<THOUGHT>shouting</THOUGHT>" + REALIST_JSON,
])
def test_json_is_recovered_from_reasoning_text(text):
    assert LLMClient._parse(Reply(text=text), RealistReport).brand_risk_score == 42


def test_reasoning_text_without_any_json_still_triggers_a_retry():
    with pytest.raises(RuntimeError):
        LLMClient._parse(Reply(text="<thought>I am still thinking about this and never answer"), RealistReport)
