import pytest

import prompts


@pytest.mark.parametrize("name, needle", [
    ("trend_hunter", "TREND HUNTER"), ("forecaster", "HYPE FORECASTER"), ("realist", "REALIST"),
    ("matchmaker", "AI-CONTENT MATCHMAKER"), ("judge", "CHIEF DECISION MAKER"), ("baseline", "confidence_score"),
])
def test_prompt_files_load(name, needle):
    text = prompts.load_prompt(name)
    assert needle in text and not text.endswith("\n")


def test_data_honesty_rules_survived_the_refactor():
    assert "DATA HONESTY" in prompts.JUDGE
    assert "GROUNDING IN REAL DATA" in prompts.FORECASTER
    assert "GROUNDING IN REAL DATA" in prompts.REALIST
