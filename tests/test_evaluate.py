import pytest

import evaluate


def test_auc_perfect_inverse_and_ties():
    assert evaluate.auc([90, 80, 20, 10], [1, 1, 0, 0]) == 1.0
    assert evaluate.auc([10, 20, 80, 90], [1, 1, 0, 0]) == 0.0
    assert evaluate.auc([50, 50, 50, 50], [1, 1, 0, 0]) == 0.5


def test_auc_undefined_with_one_class():
    assert evaluate.auc([1, 2, 3], [1, 1, 1]) is None
    assert evaluate.auc([1, 2, 3], [0, 0, 0]) is None


def test_buckets_cover_every_score():
    rows = evaluate.bucket_table([10, 49, 50, 79, 80, 100], [0, 0, 1, 0, 1, 1])
    assert [r["n"] for r in rows] == [2, 2, 2]
    assert rows[2]["hit_rate"] == 1.0 and rows[0]["hit_rate"] == 0.0


def test_threshold_stats():
    t = evaluate.threshold_stats([90, 85, 60, 95], [1, 0, 1, 1], 80)
    assert (t["flagged"], t["hits"]) == (3, 2)
    assert t["precision"] == pytest.approx(2 / 3)
    assert t["base_rate"] == 0.75
    assert t["lift"] == pytest.approx((2 / 3) / 0.75)


def test_threshold_stats_with_nothing_flagged():
    t = evaluate.threshold_stats([10, 20], [1, 0], 80)
    assert t["precision"] is None and t["lift"] is None


def test_bootstrap_is_deterministic():
    scores, labels = [90, 80, 70, 60, 50, 40, 30, 20, 10, 5], [1, 1, 1, 0, 1, 0, 0, 0, 1, 0]
    a = evaluate.summarize(scores, labels, 80)
    b = evaluate.summarize(scores, labels, 80)
    assert a["auc_ci"] == b["auc_ci"] and a["auc_ci"][0] <= a["auc"] <= a["auc_ci"][1]


def test_no_ci_for_tiny_samples():
    assert evaluate.summarize([90, 10], [1, 0], 80)["auc_ci"] is None


def test_paired_diff_sign():
    labels = [1, 1, 1, 0, 0, 0]
    good, bad = [90, 80, 70, 30, 20, 10], [50, 50, 50, 50, 50, 50]
    assert evaluate.paired_auc_diff(good, bad, labels)["diff"] == pytest.approx(0.5)


def test_report_flags_small_samples_and_synthetic_data(capsys):
    assert evaluate.main(["--synthetic"]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC DATA" in out and "Ablation" in out


def test_real_report_refuses_to_conclude_from_few_labels(tmp_db, capsys):
    import history
    for i, outcome in enumerate(["sold_well", "sold_poorly", "sold_well"]):
        history.update_outcome(history.save_evaluation(f"P{i}", "c", 1.0, "u", 85, "w", "{}"), outcome)
    assert evaluate.main([]) == 0
    assert "Too few labels" in capsys.readouterr().out


def test_no_labels_exits_with_message(tmp_db, capsys):
    assert evaluate.main([]) == 1
    assert "No labeled products" in capsys.readouterr().out


def test_report_separates_committee_scores_from_prescreen_misses(tmp_db, capsys):
    import history
    for i, outcome in enumerate(["sold_well", "sold_poorly", "sold_well"]):
        history.update_outcome(history.save_evaluation(f"P{i}", "c", 1.0, "u", 85, "w", "{}"), outcome)
    pre = history.save_evaluation("Rejected", "c", 1.0, "u", 0, "", None, stage="prescreen")
    history.update_outcome(pre, "sold_well")

    assert evaluate.main([]) == 0
    out = capsys.readouterr().out
    assert "Labeled products: **3**" in out            # the pre-screen row is not scored
    assert "Did the eliminator miss good products?" in out
    assert "**1 of 1** sold well" in out
