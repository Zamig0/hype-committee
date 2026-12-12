import json

import pytest
from pydantic import ValidationError

from models import CommitteeVerdict, HypeForecast, _flatten_to_str


def test_strings_pass_through():
    assert _flatten_to_str("Jewelry Queen") == "Jewelry Queen"


def test_dict_with_title_and_description_is_joined():
    out = _flatten_to_str({"title": "Jewelry Queen", "description": "glam"})
    assert out == "Jewelry Queen: glam"


def test_dict_with_single_known_key():
    assert _flatten_to_str({"name": "Solo"}) == "Solo"


def test_unknown_dict_falls_back_to_json():
    assert json.loads(_flatten_to_str({"x": 1})) == {"x": 1}


def test_list_is_joined_and_other_types_stringified():
    assert _flatten_to_str(["a", "b"]) == "a / b"
    assert _flatten_to_str(42) == "42"


def test_flexible_str_rescues_nested_object_from_local_model():
    hf = HypeForecast(
        aesthetic_appeal={"title": "Glow", "description": "soft"},
        emotional_triggers=["x"], impulse_buy_rationale="ok", virality_score=50,
    )
    assert hf.aesthetic_appeal == "Glow: soft"


def test_score_bounds_enforced():
    with pytest.raises(ValidationError):
        HypeForecast(aesthetic_appeal="a", emotional_triggers=[], impulse_buy_rationale="b", virality_score=101)


def test_verdict_requires_one_to_three_angles():
    base = dict(product_name="p", category="c", hype_potential_analysis="h",
                ai_content_feasibility="f", red_flags=[], confidence_score=50)
    angle = {"platform": "tiktok", "ai_video_prompt": "p", "persona_suggestion": "s"}
    with pytest.raises(ValidationError):
        CommitteeVerdict(**base, marketing_angles=[])
    with pytest.raises(ValidationError):
        CommitteeVerdict(**base, marketing_angles=[angle] * 4)
    assert CommitteeVerdict(**base, marketing_angles=[angle] * 3)


def test_schema_tells_the_model_the_score_scale():
    """Small local models sometimes answer on a 0-10 scale (seen with gemma4);
    the JSON schema sent as the tool definition must state 0-100 explicitly."""
    from models import AIContentFeasibility, RealistReport

    for model, field in [
        (HypeForecast, "virality_score"),
        (RealistReport, "brand_risk_score"),
        (AIContentFeasibility, "generation_difficulty_score"),
        (CommitteeVerdict, "confidence_score"),
    ]:
        desc = model.model_json_schema()["properties"][field]["description"]
        assert "0-100" in desc and "NOT 0-10" in desc, (model.__name__, field)
