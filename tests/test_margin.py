import pytest

from margin import estimate_margin


@pytest.mark.parametrize("cost", [None, 0, -3])
def test_no_estimate_without_valid_cost(cost):
    assert estimate_margin(cost) is None


@pytest.mark.parametrize(
    "cost, multiplier",
    [(1.0, 5.0), (5.0, 5.0), (5.01, 3.5), (15.0, 3.5), (15.01, 2.5), (30.0, 2.5), (30.01, 2.0), (100, 2.0)],
)
def test_markup_tier_boundaries(cost, multiplier):
    est = estimate_margin(cost)
    assert est["suggested_retail_usd"] == pytest.approx(round(cost * multiplier, 2))


def test_margin_arithmetic():
    est = estimate_margin(10)  # 3.5x -> 35.00 retail, 25.00 margin
    assert est["suggested_retail_usd"] == 35.0
    assert est["estimated_margin_usd"] == 25.0
    assert est["estimated_margin_pct"] == pytest.approx(71.4, abs=0.05)
    assert est["viability_label"] == "healthy"


def test_low_absolute_profit_is_risky_even_with_high_percentage():
    est = estimate_margin(1.5)  # 80% margin but only $6 profit (< $8)
    assert est["estimated_margin_pct"] == 80.0
    assert est["viability_label"] == "risky"


def test_thin_margin_label_for_expensive_items():
    est = estimate_margin(100)  # 2x markup -> exactly 50% margin
    assert est["viability_label"] == "thin_margin"


def test_result_states_it_is_not_scraped_pricing():
    assert "NOT a scraped" in estimate_margin(5)["basis"]
