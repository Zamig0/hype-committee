"""
dashboard.py
Turns committee results into the JSON the Flask dashboard renders.
Kept separate from main.py so it can be unit-tested without an LLM.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import margin
from metrics import aggregate
from models import RawProductData
from orchestrator import CommitteeRunResult


def build_record(
    result: CommitteeRunResult,
    raw: Optional[RawProductData],
    history_id: Optional[int],
    outcome: str,
) -> dict:
    v = result.verdict
    return {
        "history_id": history_id,
        "outcome": outcome,
        "product_name": v.product_name,
        "category": v.category,
        "price_usd": raw.price_usd if raw else None,
        "image_url": raw.image_urls[0] if raw and raw.image_urls else None,
        "buy_url": raw.notes if raw else None,
        "confidence_score": v.confidence_score,
        "hype_potential_analysis": v.hype_potential_analysis,
        "ai_content_feasibility": v.ai_content_feasibility,
        "red_flags": v.red_flags,
        "marketing_angles": [
            {
                "platform": m.platform,
                "ai_video_prompt": m.ai_video_prompt,
                "persona_suggestion": m.persona_suggestion,
            }
            for m in v.marketing_angles
        ],
        "component_scores": v.component_scores,
        "margin_estimate": margin.estimate_margin(raw.price_usd if raw else None),
        "meta_ads": (
            {
                "found": raw.meta_ads_found,
                "active": raw.meta_ads_active,
                "longest_running_days": raw.meta_ads_longest_running_days,
            }
            if raw and raw.meta_ads_found is not None
            else None
        ),
        "total_orders_sold": raw.total_orders_sold if raw else None,
        "similar_listings_count": raw.similar_listings_count if raw else None,
        "usage": result.metrics,          # None for results reused from the cache
        "from_cache": result.from_cache,
    }


def build_payload(
    results: List[CommitteeRunResult],
    product_lookup: Dict[str, RawProductData],
    history_ids: Dict[str, int],
    outcomes: Dict[str, str],
    threshold: int,
    calibration: dict,
    demo: bool = False,
) -> dict:
    winners = [r for r in results if r.verdict.confidence_score >= threshold]
    records = [
        build_record(
            r,
            r.raw or product_lookup.get(r.verdict.product_name),
            history_ids.get(r.verdict.product_name),
            outcomes.get(r.verdict.product_name, "untested"),
        )
        for r in winners
    ]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "demo": demo,
        "threshold": threshold,
        "total_scanned": len(results),
        "total_winners": len(winners),
        "calibration": calibration,
        "run_totals": aggregate([r.metrics for r in results if r.metrics]),
        "products": sorted(records, key=lambda x: x["confidence_score"], reverse=True),
    }
