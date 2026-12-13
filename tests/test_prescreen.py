import dataclasses

from config import get_config
from conftest import make_raw
from models import ReviewSummary, SocialEngagement
from prescreen import apply_prescreen, prescreen


def rules(raw):
    return [r.rule for r in prescreen(raw)]


def test_product_without_any_signals_passes():
    """Missing data is not evidence against a product."""
    assert prescreen(make_raw()) == []


def test_low_rating_needs_enough_reviews():
    few = make_raw(review_summaries=[ReviewSummary(source="aliexpress", average_rating=2.5, review_count=5)])
    many = make_raw(review_summaries=[ReviewSummary(source="aliexpress", average_rating=3.2, review_count=400)])
    assert rules(few) == []
    assert rules(many) == ["low_rating"]


def test_rating_boundary_is_not_rejected():
    ok = make_raw(review_summaries=[ReviewSummary(source="a", average_rating=3.8, review_count=100)])
    assert rules(ok) == []


def test_rating_uses_the_source_with_most_reviews():
    raw = make_raw(review_summaries=[
        ReviewSummary(source="small", average_rating=2.0, review_count=40),
        ReviewSummary(source="big", average_rating=4.6, review_count=5000),
    ])
    assert rules(raw) == []


def test_saturation_limit():
    assert rules(make_raw(similar_listings_count=999)) == []
    assert rules(make_raw(similar_listings_count=1000)) == ["saturated"]


def test_complaint_hits_are_summed_across_categories():
    assert rules(make_raw(complaint_signal_counts={"quality_issues": 7, "shipping_issues": 7})) == []
    assert rules(make_raw(complaint_signal_counts={"quality_issues": 9, "shipping_issues": 6})) == ["complaints"]


def test_falling_search_interest():
    falling = make_raw(social_engagement=[SocialEngagement(platform="google_trends", growth_rate_7d_pct=-31.0)])
    mild = make_raw(social_engagement=[SocialEngagement(platform="google_trends", growth_rate_7d_pct=-10.0)])
    unknown = make_raw(social_engagement=[SocialEngagement(platform="google_trends", growth_rate_7d_pct=None)])
    assert rules(falling) == ["falling_interest"]
    assert rules(mild) == [] and rules(unknown) == []


def test_multiple_rules_report_every_reason_with_numbers():
    raw = make_raw(similar_listings_count=1480,
                   social_engagement=[SocialEngagement(platform="google_trends", growth_rate_7d_pct=-31.0)])
    reasons = prescreen(raw)
    assert [r.rule for r in reasons] == ["saturated", "falling_interest"]
    assert "1480" in reasons[0].reason and "-31.0%" in reasons[1].reason


def test_apply_prescreen_splits_and_can_be_disabled():
    good, bad = make_raw("Good"), make_raw("Bad", similar_listings_count=5000)
    passed, rejected = apply_prescreen([good, bad])
    assert [p.product_name for p in passed] == ["Good"]
    assert rejected[0][0].product_name == "Bad"

    off = dataclasses.replace(get_config(), prescreen_enabled=False)
    passed, rejected = apply_prescreen([good, bad], off)
    assert len(passed) == 2 and rejected == []
