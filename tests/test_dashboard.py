from conftest import make_raw
from dashboard import build_payload
from models import CommitteeVerdict, MarketingAngle
from orchestrator import CommitteeRunResult


def result(name, score, brand_risk=30, orders=None, flags=None):
    raw = make_raw(name, total_orders_sold=orders)
    verdict = CommitteeVerdict(
        product_name=name, category="Cat", hype_potential_analysis=f"analysis of {name}",
        ai_content_feasibility="easy", red_flags=flags or [],
        marketing_angles=[MarketingAngle(platform="tiktok", ai_video_prompt="p", persona_suggestion="s")],
        confidence_score=score,
        component_scores={"virality": 80, "brand_risk": brand_risk, "ai_generation_difficulty": 10},
    )
    return CommitteeRunResult(verdict=verdict, trend_brief="b", metrics=None, raw=raw)


def payload(results, prescreened=None, top_n=None, threshold=80):
    ids = {r.verdict.product_name: i for i, r in enumerate(results, 1)}
    return build_payload(results, {}, ids, {}, threshold=threshold, calibration={},
                         prescreened=prescreened, top_n=top_n)


def test_shortlist_is_ranked_best_first_with_rank_numbers():
    p = payload([result("B", 85), result("A", 92), result("C", 81)])
    assert [x["product_name"] for x in p["products"]] == ["A", "B", "C"]
    assert [x["rank"] for x in p["products"]] == [1, 2, 3]


def test_ties_are_broken_by_lower_brand_risk_then_more_orders():
    p = payload([
        result("risky", 85, brand_risk=70, orders=9000),
        result("safe-few-orders", 85, brand_risk=20, orders=100),
        result("safe-many-orders", 85, brand_risk=20, orders=5000),
    ])
    assert [x["product_name"] for x in p["products"]] == ["safe-many-orders", "safe-few-orders", "risky"]


def test_below_threshold_products_are_eliminated_with_reasons():
    p = payload([result("Win", 90), result("Lose", 60, flags=["saturated", "returns"])])
    assert [x["product_name"] for x in p["products"]] == ["Win"]
    (e,) = p["eliminated"]
    assert e["stage"] == "committee" and e["confidence_score"] == 60
    assert "below the 80 threshold" in e["reasons"][0] and e["reasons"][1:] == ["saturated", "returns"]
    assert e["summary"] == "analysis of Lose"


def test_top_n_cuts_the_list_and_explains_the_cutoff():
    p = payload([result("A", 95), result("B", 90), result("C", 85)], top_n=2)
    assert [x["product_name"] for x in p["products"]] == ["A", "B"]
    (e,) = p["eliminated"]
    assert e["stage"] == "cutoff" and "outside the top 2" in e["reasons"][0]
    assert p["funnel"]["outside_top_n"] == 1 and p["top_n"] == 2


def test_prescreened_products_are_listed_with_their_rule_reasons():
    pre = make_raw("Junk", similar_listings_count=3000)
    p = payload([result("Win", 90)], prescreened=[(pre, ["Extremely saturated: 3000 similar listings"])])
    (e,) = p["eliminated"]
    assert e["stage"] == "prescreen" and e["confidence_score"] is None
    assert e["reasons"] == ["Extremely saturated: 3000 similar listings"]


def test_funnel_counts_add_up():
    pre = [(make_raw("P1"), ["r"]), (make_raw("P2"), ["r"])]
    p = payload([result("A", 90), result("B", 85), result("C", 50)], prescreened=pre, top_n=1)
    f = p["funnel"]
    assert (f["scanned"], f["prescreened_out"], f["evaluated"], f["shortlisted"]) == (5, 2, 3, 1)
    assert f["eliminated_by_committee"] == 1 and f["outside_top_n"] == 1
    assert len(p["eliminated"]) == f["scanned"] - f["shortlisted"]
    assert p["total_scanned"] == 5 and p["total_winners"] == 1
