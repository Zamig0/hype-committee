"""
metrics.py
Per-product accounting of LLM calls: how many, how many tokens, how long.

A RunMetrics object is created for each product evaluation and handed to the
agents, which pass it to the LLM client. Every API attempt (including failed
schema-validation retries) is recorded, so the numbers reflect real usage.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class CallRecord:
    label: str
    model: str
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    latency_s: float
    ok: bool


class RunMetrics:
    def __init__(self) -> None:
        self._calls: List[CallRecord] = []
        self._lock = threading.Lock()
        self.wall_time_s: Optional[float] = None

    def record(
        self,
        label: str,
        model: str,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        latency_s: float,
        ok: bool = True,
    ) -> None:
        with self._lock:
            self._calls.append(
                CallRecord(label, model, input_tokens, output_tokens, latency_s, ok)
            )

    @property
    def calls(self) -> List[CallRecord]:
        with self._lock:
            return list(self._calls)

    def summary(
        self,
        price_in_per_mtok: Optional[float] = None,
        price_out_per_mtok: Optional[float] = None,
    ) -> dict:
        calls = self.calls
        in_tok = sum(c.input_tokens or 0 for c in calls)
        out_tok = sum(c.output_tokens or 0 for c in calls)
        tokens_reported = any(c.input_tokens is not None for c in calls)

        by_agent: Dict[str, dict] = {}
        for c in calls:
            a = by_agent.setdefault(
                c.label or "unlabeled",
                {"calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0},
            )
            a["calls"] += 1
            a["input_tokens"] += c.input_tokens or 0
            a["output_tokens"] += c.output_tokens or 0
            a["latency_s"] = round(a["latency_s"] + c.latency_s, 3)

        cost = None
        if tokens_reported and price_in_per_mtok is not None and price_out_per_mtok is not None:
            cost = round(
                in_tok / 1e6 * price_in_per_mtok + out_tok / 1e6 * price_out_per_mtok, 4
            )

        return {
            "calls": len(calls),
            "failed_attempts": sum(1 for c in calls if not c.ok),
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "tokens_reported": tokens_reported,
            "llm_time_s": round(sum(c.latency_s for c in calls), 3),
            "wall_time_s": (
                round(self.wall_time_s, 3) if self.wall_time_s is not None else None
            ),
            "est_cost_usd": cost,
            "by_agent": by_agent,
        }


def aggregate(summaries: List[dict]) -> dict:
    """Totals across several per-product summaries (for the dashboard header)."""
    summaries = [s for s in summaries if s]
    return {
        "products": len(summaries),
        "calls": sum(s["calls"] for s in summaries),
        "total_tokens": sum(s["total_tokens"] for s in summaries),
        "tokens_reported": any(s["tokens_reported"] for s in summaries),
        "wall_time_s": round(sum(s["wall_time_s"] or 0 for s in summaries), 1),
        "est_cost_usd": (
            round(sum(s["est_cost_usd"] or 0 for s in summaries), 4)
            if any(s["est_cost_usd"] is not None for s in summaries)
            else None
        ),
    }
