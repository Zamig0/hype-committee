"""The five committee agents. LLM clients are re-exported for backward
compatibility with code that did `from agents import LLMClient`."""

from llm import LLMClient, OpenAICompatibleLLMClient, fetch_image_as_base64  # noqa: F401

from .forecaster import HypeForecasterAgent
from .judge import JudgeAgent
from .matchmaker import AIMatchmakerAgent
from .realist import RealistAgent
from .trend_hunter import TrendHunterAgent

__all__ = [
    "AIMatchmakerAgent",
    "HypeForecasterAgent",
    "JudgeAgent",
    "LLMClient",
    "OpenAICompatibleLLMClient",
    "RealistAgent",
    "TrendHunterAgent",
    "fetch_image_as_base64",
]
