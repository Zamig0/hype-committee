"""
dashboard.py
Turns committee results into the JSON the Flask dashboard renders.
Kept separate from main.py so it can be unit-tested without an LLM.

Output shape (see build_payload):
  products    the ranked SHORTLIST (score >= threshold, best first, cut to top_n)
  eliminated  everything else, each with the reasons it did not make the list:
              stage "prescreen" (cheap rules), "committee" (score below the
              threshold) or "cutoff" (good score but outside the top N)
  funnel      scanned -> pre-screened out -> evaluated -> shortlisted
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import margin
from metrics import aggregate
from models import RawProductData
from orchestrator import CommitteeRunResult


def _signals(raw: Optional[RawProductData]) -> dict:
    """Real, scraped signals shown on every card (shortlisted or eliminated)."""
    return {
        "price_usd": raw.price_usd if raw else None,
        "image_url": raw.image_urls[0] if raw and raw.image_urls else None,
        "buy_url": raw.notes if raw else None,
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
    }


def build_record(
    result: CommitteeRunResult,
    raw: Optional[RawProductData],
    history_id: Optional[int],
    outcome: str,
    rank: Optional[int] = None,
) -> dict:
    v = result.verdict
    return {
        "rank": rank,
        "history_id": history_id,
        "outcome": outcome,
        "product_name": v.product_name,
        "category": v.category,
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
        "usage": result.metrics,          # None for results reused from the cache
        "from_cache": result.from_cache,
        **_signals(raw),
    }


def _eliminated_record(
    *,
    stage: str,
    name: str,
    category: str,
    raw: Optional[RawProductData],
    reasons: List[str],
    history_id: Optional[int],
    outcome: str,
    score: Optional[int] = None,
    summary: Optional[str] = None,
) -> dict:
    return {
        "stage": stage,
        "product_name": name,
        "category": category,
        "confidence_score": score,
        "reasons": reasons,
        "summary": summary,
        "history_id": history_id,
        "outcome": outcome,
        **_signals(raw),
    }


def _rank_key(result: CommitteeRunResult):
    """Best first: higher score, then lower brand risk, then more real orders.
    (Scores vary a little between runs, so ties are broken by evidence.)"""
    cs = result.verdict.component_scores or {}
    orders = result.raw.total_orders_sold if result.raw and result.raw.total_orders_sold else 0
    return (-result.verdict.confidence_score, cs.get("brand_risk", 100), -orders)


def build_payload(
    results: List[CommitteeRunResult],
    product_lookup: Dict[str, RawProductData],
    history_ids: Dict[str, int],
    outcomes: Dict[str, str],
    threshold: int,
    calibration: dict,
    prescreened: Optional[List[Tuple[RawProductData, List[str]]]] = None,
    top_n: Optional[int] = None,
    demo: bool = False,
) -> dict:
    prescreened = prescreened or []

    def raw_of(r: CommitteeRunResult) -> Optional[RawProductData]:
        return r.raw or product_lookup.get(r.verdict.product_name)

    def ident(name: str) -> Tuple[Optional[int], str]:
        return history_ids.get(name), outcomes.get(name, "untested")

    ranked = sorted(
        (r for r in results if r.verdict.confidence_score >= threshold), key=_rank_key
    )
    shortlist = ranked[:top_n] if top_n else ranked
    cutoff = ranked[top_n:] if top_n else []
    below = sorted(
        (r for r in results if r.verdict.confidence_score < threshold),
        key=lambda r: -r.verdict.confidence_score,
    )

    products = [
        build_record(r, raw_of(r), *ident(r.verdict.product_name), rank=i)
        for i, r in enumerate(shortlist, start=1)
    ]

    eliminated: List[dict] = []
    for r in cutoff:
        v = r.verdict
        hid, outcome = ident(v.product_name)
        eliminated.append(_eliminated_record(
            stage="cutoff", name=v.product_name, category=v.category, raw=raw_of(r),
            reasons=[f"Scored {v.confidence_score}, but outside the top {top_n} shortlist"]
                    + list(v.red_flags[:3]),
            history_id=hid, outcome=outcome, score=v.confidence_score,
            summary=v.hype_potential_analysis,
        ))
    for r in below:
        v = r.verdict
        hid, outcome = ident(v.product_name)
        eliminated.append(_eliminated_record(
            stage="committee", name=v.product_name, category=v.category, raw=raw_of(r),
            reasons=[f"Committee score {v.confidence_score} is below the {threshold} threshold"]
                    + list(v.red_flags[:4]),
            history_id=hid, outcome=outcome, score=v.confidence_score,
            summary=v.hype_potential_analysis,
        ))
    for raw, reasons in prescreened:
        hid, outcome = ident(raw.product_name)
        eliminated.append(_eliminated_record(
            stage="prescreen", name=raw.product_name, category=raw.category, raw=raw,
            reasons=reasons, history_id=hid, outcome=outcome,
        ))

    scanned = len(results) + len(prescreened)
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "demo": demo,
        "threshold": threshold,
        "top_n": top_n,
        "funnel": {
            "scanned": scanned,
            "prescreened_out": len(prescreened),
            "evaluated": len(results),
            "shortlisted": len(products),
            "eliminated_by_committee": len(below),
            "outside_top_n": len(cutoff),
        },
        "total_scanned": scanned,
        "total_winners": len(products),
        "calibration": calibration,
        "run_totals": aggregate([r.metrics for r in results if r.metrics]),
        "products": products,
        "eliminated": eliminated,
    }
