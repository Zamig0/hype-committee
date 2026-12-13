"""
prescreen.py
Cheap, deterministic elimination rules applied BEFORE the LLM committee.

Why: most candidates in a scan are obviously unattractive from hard numbers
alone (bad ratings, extreme saturation, collapsing interest, piles of
complaints). Sending them through five LLM calls wastes minutes per product.

Design rules:
  * Only REAL scraped signals are used -- never an LLM opinion.
  * A rule fires only when its data exists. Missing data is not evidence.
  * Every rejection carries a human-readable reason, shown in the dashboard,
    so a wrongly eliminated product can be spotted and overruled.
  * Thresholds live in config.py.

Note: the scraper has already collected the detail data by the time this runs,
so this saves LLM time, not ScraperAPI credits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from config import Config, get_config
from models import RawProductData


@dataclass(frozen=True)
class Rejection:
    rule: str
    reason: str


def _best_rating(raw: RawProductData) -> Optional[Tuple[float, int]]:
    """(average_rating, review_count) from the review source with most reviews."""
    candidates = [
        (r.average_rating, r.review_count or 0)
        for r in raw.review_summaries
        if r.average_rating is not None
    ]
    return max(candidates, key=lambda c: c[1]) if candidates else None


def prescreen(raw: RawProductData, cfg: Optional[Config] = None) -> List[Rejection]:
    """Returns the rules this product fails (empty list = passes)."""
    cfg = cfg or get_config()
    out: List[Rejection] = []

    rating = _best_rating(raw)
    if rating and rating[1] >= cfg.prescreen_min_reviews and rating[0] < cfg.prescreen_min_rating:
        out.append(Rejection(
            "low_rating",
            f"Low rating: {rating[0]:.1f} over {rating[1]} reviews "
            f"(minimum {cfg.prescreen_min_rating:.1f})",
        ))

    if (
        raw.similar_listings_count is not None
        and raw.similar_listings_count >= cfg.prescreen_max_similar_listings
    ):
        out.append(Rejection(
            "saturated",
            f"Extremely saturated: {raw.similar_listings_count} similar listings "
            f"(limit {cfg.prescreen_max_similar_listings})",
        ))

    if raw.complaint_signal_counts:
        hits = sum(raw.complaint_signal_counts.values())
        if hits >= cfg.prescreen_max_complaint_hits:
            out.append(Rejection(
                "complaints",
                f"Many complaint signals in reviews: {hits} hits "
                f"(limit {cfg.prescreen_max_complaint_hits})",
            ))

    for s in raw.social_engagement:
        g = s.growth_rate_7d_pct
        if s.platform == "google_trends" and g is not None and g <= cfg.prescreen_min_trend_growth_pct:
            out.append(Rejection(
                "falling_interest",
                f"Search interest falling fast: {g:+.1f}% over 7 days "
                f"(limit {cfg.prescreen_min_trend_growth_pct:+.0f}%)",
            ))
            break

    return out


def apply_prescreen(
    products: List[RawProductData], cfg: Optional[Config] = None
) -> Tuple[List[RawProductData], List[Tuple[RawProductData, List[Rejection]]]]:
    """Splits products into (passed, rejected-with-reasons)."""
    cfg = cfg or get_config()
    if not cfg.prescreen_enabled:
        return list(products), []
    passed: List[RawProductData] = []
    rejected: List[Tuple[RawProductData, List[Rejection]]] = []
    for p in products:
        reasons = prescreen(p, cfg)
        if reasons:
            rejected.append((p, reasons))
        else:
            passed.append(p)
    return passed, rejected
