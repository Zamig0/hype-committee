"""
llm.py
Provider-agnostic LLM clients.

Agents only depend on three methods: structured_call(), structured_call_with_image()
and text_call(). Backends implement two small hooks (`_send`, `_send_text`);
schema validation, retry-with-correction and usage metering live in the base
class so they behave identically for every provider.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple, Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from config import get_config
from metrics import RunMetrics

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger("hype_committee")


def _with_schema_retry(build_and_parse: Callable[[str], T], user_content: str, max_retries: int = 2) -> T:
    """Local models sometimes break the schema (missing field, empty answer).
    Instead of losing the product, retry up to `max_retries` times with a
    correction note appended to the prompt."""
    content = user_content
    last_exc: Exception = RuntimeError("unknown error")
    for attempt in range(max_retries + 1):
        try:
            return build_and_parse(content)
        except (ValidationError, RuntimeError) as e:
            last_exc = e
            if attempt < max_retries:
                logger.warning(
                    "Schema validation failed (attempt %d/%d), retrying with a "
                    "correction note: %s",
                    attempt + 1, max_retries + 1, str(e)[:200],
                )
                content = (
                    user_content
                    + f"\n\n[SYSTEM CORRECTION -- attempt {attempt + 2}] Your previous "
                      f"response did not match the required schema exactly "
                      f"({type(e).__name__}: {str(e)[:300]}). Every field must be "
                      f"present and the correct type -- text fields must be plain "
                      f"strings, NOT nested objects/dicts. Try again, strictly "
                      f"following the schema this time."
                )
                continue
            raise
    raise last_exc


def fetch_image_as_base64(url: str, timeout: int = 15) -> Optional[Tuple[str, str]]:
    """Download an image -> (base64, media_type), or None on failure."""
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
        if not content_type or not content_type.startswith("image/"):
            ext = url.lower().split("?")[0].rsplit(".", 1)[-1]
            content_type = {
                "jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                "webp": "image/webp", "gif": "image/gif",
            }.get(ext, "image/jpeg")
        return base64.b64encode(response.content).decode("utf-8"), content_type
    except Exception:
        return None


class LLMRequestError(Exception):
    """The provider rejected a request (bad model name, bad parameter, auth...).
    Carries the provider's own error text: some OpenAI-compatible servers (Gemini)
    return an error body the OpenAI SDK cannot parse, which would otherwise leave
    only "Error code: 400" with no reason."""


def _with_provider_detail(exc: Exception) -> Exception:
    response = getattr(exc, "response", None)
    body = getattr(response, "text", None)
    if not body:
        return exc
    status = getattr(response, "status_code", "?")
    return LLMRequestError(f"{type(exc).__name__} (HTTP {status}): {str(body).strip()[:800]}")


@dataclass
class Reply:
    """Raw backend answer. Either `data` (tool-call arguments as a dict) or
    `text` (plain content) is set; tokens may be None if not reported."""

    data: Optional[dict] = None
    text: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


_THOUGHT_RE = re.compile(r"<thought>.*?</thought>", re.DOTALL | re.IGNORECASE)


def _extract_json_text(content: str) -> str:
    """Models with built-in reasoning (Gemma 4, ...) sometimes answer in plain text with their
    thinking inlined as <thought>...</thought> before the JSON. Drop the thinking, strip code
    fences, and if prose is still wrapped around the object, keep just the outermost {...}."""
    text = _strip_fences(_THOUGHT_RE.sub("", content or ""))
    try:
        json.loads(text)
        return text
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        return text[start:end + 1] if 0 <= start < end else text


def _strip_fences(content: str) -> str:
    content = (content or "").strip()
    if content.startswith("```"):
        content = content.strip("`")
        content = content.split("\n", 1)[-1] if "\n" in content else content
    return content.strip()


class LLMClient:
    """Base client; the default backend is the Anthropic SDK (tool-use for
    structured output). Subclass and override `_send` / `_send_text` to add
    another provider."""

    def __init__(self, model: Optional[str] = None, max_tokens: Optional[int] = None):
        cfg = get_config()
        self.model = model or cfg.anthropic_model
        self.max_tokens = max_tokens or cfg.max_tokens
        self._client = None  # lazy so the module imports without the SDK

    # ---- backend hooks -------------------------------------------------- #

    def _client_instance(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        return self._client

    def _send(
        self,
        system_prompt: str,
        content: str,
        schema_model: Type[BaseModel],
        image: Optional[Tuple[str, str]] = None,
    ) -> Reply:
        client = self._client_instance()
        tool_name = f"emit_{schema_model.__name__.lower()}"
        tool_schema = {
            "name": tool_name,
            "description": f"Return the analysis as {schema_model.__name__}.",
            "input_schema": schema_model.model_json_schema(),
        }
        if image:
            b64, media_type = image
            user_msg: Any = [
                {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                {"type": "text", "text": content},
            ]
        else:
            user_msg = content

        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system_prompt,
            tools=[tool_schema],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": user_msg}],
        )
        usage = getattr(response, "usage", None)
        tin, tout = getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None)
        for block in response.content:
            if block.type == "tool_use" and block.name == tool_name:
                return Reply(data=block.input, input_tokens=tin, output_tokens=tout)
        return Reply(input_tokens=tin, output_tokens=tout)

    def _send_text(self, system_prompt: str, content: str, max_tokens: int) -> Reply:
        client = self._client_instance()
        kwargs: dict = dict(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": content}],
        )
        if system_prompt:
            kwargs["system"] = system_prompt
        response = client.messages.create(**kwargs)
        usage = getattr(response, "usage", None)
        return Reply(
            text="".join(b.text for b in response.content if b.type == "text"),
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
        )

    # ---- shared logic --------------------------------------------------- #

    @staticmethod
    def _parse(reply: Reply, schema_model: Type[T]) -> T:
        if reply.data is not None:
            return schema_model.model_validate(reply.data)
        if reply.text:
            content = _extract_json_text(reply.text)
            try:
                return schema_model.model_validate(json.loads(content))
            except (json.JSONDecodeError, ValueError) as exc:
                raise RuntimeError(
                    f"{schema_model.__name__}: model did not return a usable tool "
                    f"call or parseable JSON. Raw content: {content[:500]!r}"
                ) from exc
        raise RuntimeError(
            f"{schema_model.__name__}: model did not return the expected tool call."
        )

    def _structured(
        self,
        system_prompt: str,
        user_content: str,
        schema_model: Type[T],
        image: Optional[Tuple[str, str]],
        meter: Optional[RunMetrics],
        label: str,
    ) -> T:
        def once(content: str) -> T:
            start = time.perf_counter()
            try:
                reply = self._send(system_prompt, content, schema_model, image)
            except Exception:
                if meter:
                    meter.record(label, self.model, None, None, time.perf_counter() - start, False)
                raise
            elapsed = time.perf_counter() - start
            try:
                parsed = self._parse(reply, schema_model)
            except Exception:
                # The API call happened and cost tokens even though parsing failed.
                if meter:
                    meter.record(label, self.model, reply.input_tokens, reply.output_tokens, elapsed, False)
                raise
            if meter:
                meter.record(label, self.model, reply.input_tokens, reply.output_tokens, elapsed, True)
            return parsed

        return _with_schema_retry(once, user_content, get_config().schema_max_retries)

    # ---- public API ----------------------------------------------------- #

    def structured_call(
        self,
        system_prompt: str,
        user_content: str,
        schema_model: Type[T],
        *,
        meter: Optional[RunMetrics] = None,
        label: str = "",
    ) -> T:
        return self._structured(system_prompt, user_content, schema_model, None, meter, label)

    def structured_call_with_image(
        self,
        system_prompt: str,
        user_text: str,
        image_base64: str,
        image_media_type: str,
        schema_model: Type[T],
        *,
        meter: Optional[RunMetrics] = None,
        label: str = "",
    ) -> T:
        return self._structured(
            system_prompt, user_text, schema_model, (image_base64, image_media_type), meter, label
        )

    def text_call(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: Optional[int] = None,
        *,
        meter: Optional[RunMetrics] = None,
        label: str = "",
    ) -> str:
        start = time.perf_counter()
        try:
            reply = self._send_text(system_prompt, user_content, max_tokens or self.max_tokens)
        except Exception:
            if meter:
                meter.record(label, self.model, None, None, time.perf_counter() - start, False)
            raise
        if meter:
            meter.record(
                label, self.model, reply.input_tokens, reply.output_tokens,
                time.perf_counter() - start, True,
            )
        return reply.text or ""


class OpenAICompatibleLLMClient(LLMClient):
    """
    Talks to any server exposing an OpenAI-compatible /v1/chat/completions
    endpoint with tool calling (Ollama, llama.cpp, vLLM, LM Studio, ...).
    No OpenAI account needed for local servers.

        Ollama    -> http://localhost:11434/v1
        llama.cpp -> http://localhost:8080/v1
        vLLM      -> http://localhost:8000/v1
        LM Studio -> http://localhost:1234/v1
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: str = "not-needed",
        max_tokens: Optional[int] = None,
        tool_choice: str = "forced",
        max_retries: int = 2,
    ):
        """
        tool_choice: "forced" pins the call to our function (Ollama, llama.cpp, vLLM, ...).
            "auto" lets the server decide -- used for providers whose OpenAI-compatible
            endpoint documents only tool_choice="auto" (Gemini). The prompt already
            demands the function call, and plain-JSON replies are parsed as a fallback.
        max_retries: HTTP-level retries (rate limits / transient errors) done by the SDK
            with backoff; hosted free tiers need more than the SDK default of 2.
        """
        cfg = get_config()
        super().__init__(model=model or cfg.local_model, max_tokens=max_tokens)
        self.base_url = base_url or cfg.local_base_url
        self.api_key = api_key
        self.tool_choice = tool_choice
        self.max_retries = max_retries

    def _client_instance(self):
        if self._client is None:
            import openai

            self._client = openai.OpenAI(
                base_url=self.base_url, api_key=self.api_key, max_retries=self.max_retries
            )
        return self._client

    @staticmethod
    def _usage(response) -> Tuple[Optional[int], Optional[int]]:
        usage = getattr(response, "usage", None)
        return (
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
        )

    def _send(
        self,
        system_prompt: str,
        content: str,
        schema_model: Type[BaseModel],
        image: Optional[Tuple[str, str]] = None,
    ) -> Reply:
        client = self._client_instance()
        tool_name = f"emit_{schema_model.__name__.lower()}"
        tool_schema = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": f"Return the analysis as {schema_model.__name__}.",
                "parameters": schema_model.model_json_schema(),
            },
        }

        if image:
            b64, media_type = image
            system = system_prompt
            user_msg: Any = [
                {"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{b64}"}},
                {"type": "text", "text": content},
            ]
        else:
            # Strict instructions: small local models love to echo the input
            # or nest objects inside string fields.
            system = system_prompt + (
                f"\n\nCRITICAL INSTRUCTION: You MUST call the function '{tool_name}'. "
                "DO NOT copy the input data. You must generate completely NEW analysis. "
                "Your output MUST perfectly match the JSON schema. "
                "ABSOLUTE RULE 1: Any field that expects a string MUST be a plain text string "
                "(e.g. \"my text\"). NEVER output nested dictionaries like {\"title\": \"...\"} "
                "for a string field! "
                "ABSOLUTE RULE 2: If a field expects a list of objects (like 'marketing_angles'), "
                "every object MUST contain ALL required keys. "
                "EXAMPLE OF CORRECT 'marketing_angles' FORMAT: "
                '[{"platform": "tiktok", "ai_video_prompt": "a simple text prompt", '
                '"persona_suggestion": "a simple text persona"}]'
            )
            user_msg = content

        try:
            response = client.chat.completions.create(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
                tools=[tool_schema],
                tool_choice=(
                    "auto" if self.tool_choice == "auto"
                    else {"type": "function", "function": {"name": tool_name}}
                ),
            )
        except Exception as e:
            raise _with_provider_detail(e) from e
        tin, tout = self._usage(response)
        message = response.choices[0].message
        if message.tool_calls:
            arguments = message.tool_calls[0].function.arguments
            try:
                return Reply(data=json.loads(arguments), input_tokens=tin, output_tokens=tout)
            except json.JSONDecodeError:
                # Malformed arguments: let the shared parser fail -> retry path.
                return Reply(text=arguments, input_tokens=tin, output_tokens=tout)
        return Reply(text=message.content or "", input_tokens=tin, output_tokens=tout)

    def _send_text(self, system_prompt: str, content: str, max_tokens: int) -> Reply:
        client = self._client_instance()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        try:
            response = client.chat.completions.create(
                model=self.model, max_tokens=max_tokens, messages=messages
            )
        except Exception as e:
            raise _with_provider_detail(e) from e
        tin, tout = self._usage(response)
        return Reply(
            text=response.choices[0].message.content or "",
            input_tokens=tin,
            output_tokens=tout,
        )


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def make_llm(backend: str, model: Optional[str] = None, base_url: Optional[str] = None) -> LLMClient:
    """Factory used by main.py and evaluate.py. Raises ValueError with a readable
    message when a backend is missing something it needs."""
    if backend == "anthropic":
        return LLMClient(model=model)
    if backend == "gemini":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Create a key in Google AI Studio and export it "
                "(set GEMINI_API_KEY=... on Windows)."
            )
        if not model:
            raise ValueError(
                "--model is required with --backend gemini (model names change often; "
                "pick a current Flash model from Google's model list)."
            )
        return OpenAICompatibleLLMClient(
            model=model, base_url=base_url or GEMINI_BASE_URL, api_key=key,
            tool_choice="auto", max_retries=6,
        )
    return OpenAICompatibleLLMClient(model=model, base_url=base_url)
