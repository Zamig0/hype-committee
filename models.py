"""
models.py
Pydantic data models shared across the agent pipeline.

Two families of models:
  1. INPUT  - raw scraped product data (what The Trend Hunter produces / ingests)
  2. OUTPUT - the structured judgments each agent produces, culminating in the
              final committee verdict returned to the caller.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Annotated, Dict, List, Optional

from pydantic import BaseModel, BeforeValidator, Field


def _flatten_to_str(v):
    """Local models (especially small/medium Ollama models) sometimes return an
    object where a plain string is expected -- e.g. for persona_suggestion,
    {'title': 'Jewelry Queen', 'description': '...'} instead of
    'Jewelry Queen'. That used to crash the whole committee run and silently
    lose the product. This validator turns dict/list values arriving in
    string fields into a sensible string instead of crashing."""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        parts = []
        for key in ("title", "name", "summary", "description", "text", "value"):
            val = v.get(key)
            if isinstance(val, str) and val:
                parts.append(val)
        if parts:
            return ": ".join(parts) if len(parts) > 1 else parts[0]
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return " / ".join(str(item) for item in v)
    return str(v)


# Use for free-text (prose) fields -- not for short label/enum fields (those
# usually come back right, and needless flexibility could hide real bugs).
FlexibleStr = Annotated[str, BeforeValidator(_flatten_to_str)]


# --------------------------------------------------------------------------- #
# INPUT MODELS
# --------------------------------------------------------------------------- #

class SocialEngagement(BaseModel):
    platform: str = Field(..., description="e.g. 'tiktok', 'pinterest', 'instagram'")
    hashtag_or_tag: Optional[str] = None
    view_count: Optional[int] = None
    like_count: Optional[int] = None
    post_count: Optional[int] = None
    growth_rate_7d_pct: Optional[float] = Field(
        None, description="% change in mentions/engagement over the last 7 days"
    )


class ReviewSummary(BaseModel):
    source: str = Field(..., description="e.g. 'amazon', 'aliexpress'")
    average_rating: Optional[float] = None
    review_count: Optional[int] = None
    top_positive_snippet: Optional[str] = None
    top_negative_snippet: Optional[str] = None


class RawProductData(BaseModel):
    """The payload The Trend Hunter agent assembles / ingests for one candidate product."""

    product_name: str
    source_platform: str = Field(..., description="Where this candidate was discovered")
    category: str
    description: str
    price_usd: Optional[float] = None
    supplier_cost_usd: Optional[float] = None
    image_urls: List[str] = Field(default_factory=list)
    social_engagement: List[SocialEngagement] = Field(default_factory=list)
    review_summaries: List[ReviewSummary] = Field(default_factory=list)
    total_orders_sold: Optional[int] = Field(
        None,
        description=(
            "Real purchase-count signal when available (e.g. AliExpress "
            "'orders' count on the product page). This is a genuine demand "
            "signal, unlike social_engagement guesses -- prefer this field "
            "when grounding virality/demand claims."
        ),
    )
    similar_listings_count: Optional[int] = Field(
        None,
        description=(
            "How many other listings turned up in a broad marketplace search "
            "for this product's name -- a real (if rough) market-saturation "
            "proxy. High count = likely oversaturated; low count = less "
            "competition (or a niche/new item)."
        ),
    )
    complaint_signal_counts: Optional[Dict[str, int]] = Field(
        None,
        description=(
            "Keyword-category hit counts scanned from real review/page text "
            "(e.g. {'quality_issues': 3, 'shipping_issues': 1}). Nonzero "
            "counts are real evidence of recurring complaints, not a guess."
        ),
    )
    meta_ads_found: Optional[int] = Field(
        None,
        description="Real count of matching ads found in Meta Ad Library (public, official API).",
    )
    meta_ads_active: Optional[int] = Field(
        None,
        description="Of the ads found, how many are still actively running (strong 'this is profitable' signal).",
    )
    meta_ads_longest_running_days: Optional[int] = Field(
        None,
        description="Longest continuous run of a matching ad, in days -- longer = stronger evidence it converts.",
    )
    discovered_at: Optional[str] = None
    notes: Optional[str] = None


# --------------------------------------------------------------------------- #
# INTERMEDIATE AGENT OUTPUT MODELS
# --------------------------------------------------------------------------- #

class HypeForecast(BaseModel):
    """Output of The Hype Forecaster (positive agent)."""

    aesthetic_appeal: FlexibleStr
    emotional_triggers: List[str]
    relevant_subcultures: List[str] = Field(
        default_factory=list, description="e.g. #gothcore, #techwear, #cleangirl"
    )
    impulse_buy_rationale: FlexibleStr
    virality_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Integer on a 0-100 scale (NOT 0-10). 0 = no viral potential, 100 = extremely viral.",
    )


class RealistReport(BaseModel):
    """Output of The Realist/Skeptic (negative agent)."""

    logistical_risks: List[str]
    quality_concerns: List[str]
    market_saturation_assessment: FlexibleStr
    estimated_return_rate_risk: FlexibleStr = Field(
        ..., description="'low' | 'medium' | 'high' plus brief justification"
    )
    brand_risk_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Integer on a 0-100 scale (NOT 0-10). Higher = more risk to brand reputation.",
    )


class AIFeasibilityVerdict(str, Enum):
    EASY = "easy"
    MODERATE = "moderate"
    DIFFICULT = "difficult"
    REJECTED = "rejected"


class AIContentFeasibility(BaseModel):
    """Output of The AI-Content Matchmaker (technical feasibility agent)."""

    verdict: AIFeasibilityVerdict = Field(
        ..., description="Exactly one of: easy, moderate, difficult, rejected (lowercase)."
    )
    reasoning: FlexibleStr
    has_complex_mechanical_parts: bool
    has_specific_logos_or_text: bool
    is_apparel_or_silhouette_based: bool
    generation_difficulty_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Integer on a 0-100 scale (NOT 0-10). Higher = harder for AI generators to replicate.",
    )
    recommended_generation_approach: FlexibleStr = Field(
        ..., description="e.g. 'image-to-video with static product overlay'"
    )


# --------------------------------------------------------------------------- #
# FINAL COMMITTEE OUTPUT
# --------------------------------------------------------------------------- #

class MarketingAngle(BaseModel):
    # Defaults to tiktok: small local models sometimes forget this field, and
    # losing a whole product over it is worse than a wrong-platform label.
    platform: str = Field("tiktok", description="'tiktok' | 'instagram_reels'")
    ai_video_prompt: FlexibleStr
    persona_suggestion: FlexibleStr = Field(
        ..., description="Short description of the AI persona archetype to use"
    )


class CommitteeVerdict(BaseModel):
    """The final structured JSON contract required by the spec."""

    # product_name / category are always overwritten from the input data by the
    # Judge agent, so the model is not required to produce them.
    product_name: str = ""
    category: str = ""
    hype_potential_analysis: FlexibleStr
    ai_content_feasibility: FlexibleStr
    red_flags: List[str]
    marketing_angles: List[MarketingAngle] = Field(..., min_length=1, max_length=3)
    confidence_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Integer on a 0-100 scale (NOT 0-10). Overall suitability of the product.",
    )

    # Extra transparency fields (not required by spec, but useful for debugging /
    # auditing why the Judge reached its number). Safe to ignore downstream.
    component_scores: Optional[dict] = Field(
        default=None,
        description="e.g. {'virality': 80, 'brand_risk': 30, 'ai_feasibility': 90}",
    )
