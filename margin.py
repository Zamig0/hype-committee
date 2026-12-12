"""
margin.py
Simple, deterministic profit-margin estimator.

Deliberate design decision: we do NOT let the LLM compute this. Margin is plain
arithmetic -- asking a language model "what is a 70% margin on this cost" only
adds hallucination risk. Instead we apply commonly accepted dropshipping markup
rules directly in Python.

Honesty note: this does NOT scrape real competitor retail prices (scanning
Amazon/Etsy is a separate ToS/complexity problem we do not take on here).
Instead it applies a rule of thumb -- "in this industry, this much markup
typically works in this cost range" -- so it is an ESTIMATE / CALCULATOR, not a
scraped competitor price. The dashboard makes that distinction explicit.
"""

from __future__ import annotations

from typing import Optional

# (upper cost bound, suggested markup multiplier) -- low-cost products need a
# higher markup to cover TikTok/Meta ad CPA (typically $8-15); high-cost
# products can reach enough absolute profit even at a lower percentage.
_MARKUP_TIERS = [
    (5.0, 5.0),
    (15.0, 3.5),
    (30.0, 2.5),
    (float("inf"), 2.0),
]

# In a typical mixed organic + paid TikTok/Reels campaign the ad cost per sale
# lands roughly in this range. If absolute profit is below it, the campaign can
# lose money even when the percentage margin looks good.
_MIN_HEALTHY_MARGIN_USD = 8.0


def estimate_margin(cost_usd: Optional[float]) -> Optional[dict]:
    """cost_usd -- AliExpress / supplier cost. Returns None (when there is no
    price) or a dict with:
        suggested_retail_usd, estimated_margin_usd, estimated_margin_pct,
        viability_label ("healthy" | "thin_margin" | "risky"), note
    """
    if cost_usd is None or cost_usd <= 0:
        return None

    multiplier = next(m for limit, m in _MARKUP_TIERS if cost_usd <= limit)
    suggested_retail = round(cost_usd * multiplier, 2)
    margin_usd = round(suggested_retail - cost_usd, 2)
    margin_pct = round((margin_usd / suggested_retail) * 100, 1) if suggested_retail > 0 else 0.0

    if margin_usd < _MIN_HEALTHY_MARGIN_USD:
        viability = "risky"
        note = (
            f"Even if the percentage margin looks good, the absolute profit "
            f"(${margin_usd}) can fall below a typical ad cost per sale "
            f"(~${_MIN_HEALTHY_MARGIN_USD}+) -- hard to scale with ads."
        )
    elif margin_pct < 55:
        viability = "thin_margin"
        note = "The margin can work but is tight -- returns or ad costs may erode it."
    else:
        viability = "healthy"
        note = "The margin leaves reasonable room to scale with ads."

    return {
        "cost_usd": round(cost_usd, 2),
        "suggested_retail_usd": suggested_retail,
        "estimated_margin_usd": margin_usd,
        "estimated_margin_pct": margin_pct,
        "viability_label": viability,
        "note": note,
        "basis": "calculator (typical dropshipping markup rule) -- NOT a scraped competitor price",
    }
