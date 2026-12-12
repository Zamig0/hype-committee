"""System prompts live as plain Markdown files next to this module so they
can be reviewed and diffed like documentation instead of being buried in code."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

_DIR = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def load_prompt(name: str) -> str:
    return (_DIR / f"{name}.md").read_text(encoding="utf-8").rstrip("\n")


TREND_HUNTER = load_prompt("trend_hunter")
FORECASTER = load_prompt("forecaster")
REALIST = load_prompt("realist")
MATCHMAKER = load_prompt("matchmaker")
JUDGE = load_prompt("judge")
BASELINE = load_prompt("baseline")
