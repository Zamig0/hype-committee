"""
orchestrator.py
Runs the full Evaluation Committee pipeline for one or many candidate products.

    RawProductData
          |
    TrendHunterAgent.enrich()  -> trend_brief
          |
    +-----+------------------+------------------+
    v                        v                  v
 HypeForecaster          Realist           AIMatchmaker     (independent -> run concurrently)
    +-----+------------------+------------------+
                             |
                        JudgeAgent  ->  CommitteeVerdict

Every LLM call is metered (calls / tokens / latency) per product.
"""

from __future__ import annotations

import concurrent.futures as cf
import logging
import time
from dataclasses import dataclass
from typing import List, Optional

from agents import (
    AIMatchmakerAgent,
    HypeForecasterAgent,
    JudgeAgent,
    LLMClient,
    RealistAgent,
    TrendHunterAgent,
)
from config import get_config
from metrics import RunMetrics
from models import CommitteeVerdict, RawProductData

logger = logging.getLogger("hype_committee")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


@dataclass
class CommitteeRunResult:
    verdict: CommitteeVerdict
    trend_brief: str
    metrics: Optional[dict] = None          # RunMetrics.summary(); None for cached results
    raw: Optional[RawProductData] = None
    from_cache: bool = False


class HypeDropshippingCommittee:
    """High-level facade: feed it RawProductData, get back a CommitteeVerdict."""

    def __init__(self, llm: Optional[LLMClient] = None, vision_llm: Optional[LLMClient] = None):
        """
        llm: text model for Trend Hunter, Forecaster, Realist and Judge.
        vision_llm: optional separate vision model for the AI-Content Matchmaker.
            If omitted the Matchmaker uses `llm` and guesses vision support from
            the model name (see AIMatchmakerAgent).
        """
        self.llm = llm or LLMClient()
        self.trend_hunter = TrendHunterAgent(self.llm)
        self.forecaster = HypeForecasterAgent(self.llm)
        self.realist = RealistAgent(self.llm)
        self.matchmaker = AIMatchmakerAgent(vision_llm or self.llm)
        self.judge = JudgeAgent(self.llm)

    def evaluate_product(self, raw: RawProductData) -> CommitteeRunResult:
        logger.info("Evaluating product: %s", raw.product_name)
        meter = RunMetrics()
        started = time.perf_counter()

        trend_brief = self.trend_hunter.enrich(raw, meter=meter)
        logger.info("Trend Hunter brief ready for '%s'", raw.product_name)

        with cf.ThreadPoolExecutor(max_workers=3) as executor:
            f_forecast = executor.submit(self.forecaster.run, raw, trend_brief, meter)
            f_realist = executor.submit(self.realist.run, raw, trend_brief, meter)
            f_feasibility = executor.submit(self.matchmaker.run, raw, meter)

            forecast = f_forecast.result()
            realist_report = f_realist.result()
            feasibility = f_feasibility.result()

        logger.info(
            "Sub-agent scores for '%s' -> virality=%d, brand_risk=%d, ai_difficulty=%d",
            raw.product_name,
            forecast.virality_score,
            realist_report.brand_risk_score,
            feasibility.generation_difficulty_score,
        )

        verdict = self.judge.run(raw, forecast, realist_report, feasibility, meter=meter)
        meter.wall_time_s = time.perf_counter() - started

        cfg = get_config()
        summary = meter.summary(cfg.price_in_per_mtok, cfg.price_out_per_mtok)
        logger.info(
            "Final confidence score for '%s': %d/100 (%d LLM calls, %.1fs)",
            raw.product_name, verdict.confidence_score, summary["calls"], meter.wall_time_s,
        )
        return CommitteeRunResult(
            verdict=verdict, trend_brief=trend_brief, metrics=summary, raw=raw
        )

    def evaluate_batch(
        self, products: List[RawProductData], max_workers: Optional[int] = None
    ) -> List[CommitteeRunResult]:
        """Evaluate many products concurrently (one committee run per product).
        A product whose evaluation raises is logged and skipped."""
        workers = max_workers or get_config().batch_workers
        results: List[CommitteeRunResult] = []
        with cf.ThreadPoolExecutor(max_workers=workers) as executor:
            future_map = {executor.submit(self.evaluate_product, p): p for p in products}
            for future in cf.as_completed(future_map):
                product = future_map[future]
                try:
                    results.append(future.result())
                except Exception:
                    logger.exception("Failed to evaluate product: %s", product.product_name)
        return results

    @staticmethod
    def to_json(result: CommitteeRunResult) -> str:
        return result.verdict.model_dump_json(indent=2)
