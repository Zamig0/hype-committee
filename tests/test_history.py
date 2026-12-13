import sqlite3
from datetime import datetime, timedelta, timezone

import history


def _save(name="A", score=85, **kw):
    return history.save_evaluation(name, "Cat", 5.0, "https://x", score, "why", "{}", **kw)


def test_save_and_list(tmp_db):
    _save("A")
    rows = history.list_recent()
    assert len(rows) == 1 and rows[0]["product_name"] == "A" and rows[0]["outcome"] == "untested"


def test_dedup_finds_recent_but_not_old(tmp_db):
    eval_id = _save("A")
    assert history.find_recent_evaluation("A", within_days=7)["id"] == eval_id
    assert history.find_recent_evaluation("B", within_days=7) is None

    old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    with sqlite3.connect(tmp_db) as conn:
        conn.execute("UPDATE evaluations SET evaluated_at = ? WHERE id = ?", (old, eval_id))
    assert history.find_recent_evaluation("A", within_days=7) is None
    assert history.find_recent_evaluation("A", within_days=30) is not None


def test_update_outcome(tmp_db):
    eval_id = _save("A")
    assert history.update_outcome(eval_id, "sold_well", "great") is True
    assert history.update_outcome(9999, "sold_well") is False
    assert history.list_recent()[0]["outcome"] == "sold_well"


def test_calibration_counts_only_winners_and_flags_small_samples(tmp_db):
    ids = [_save(f"P{i}", 90) for i in range(3)] + [_save("low", 40)]
    history.update_outcome(ids[0], "sold_well")
    history.update_outcome(ids[1], "sold_poorly")
    history.update_outcome(ids[3], "sold_well")  # low scorer: must not count

    stats = history.get_calibration_stats()
    assert stats["total_winners_ever"] == 3
    assert stats["tested_count"] == 2
    assert stats["sold_well_count"] == 1
    assert stats["hit_rate_pct"] == 50.0
    assert stats["reliable"] is False  # fewer than 5 tests


def test_calibration_reliable_with_enough_tests(tmp_db):
    for i in range(5):
        history.update_outcome(_save(f"P{i}", 90), "sold_well")
    stats = history.get_calibration_stats()
    assert stats["reliable"] is True and stats["hit_rate_pct"] == 100.0


def test_hit_rate_is_none_without_tests(tmp_db):
    _save("A")
    assert history.get_calibration_stats()["hit_rate_pct"] is None


def test_list_labeled_returns_only_real_outcomes(tmp_db):
    a, b, _c = _save("A"), _save("B"), _save("C")
    history.update_outcome(a, "sold_well")
    history.update_outcome(b, "not_tested")
    assert [r["product_name"] for r in history.list_labeled()] == ["A"]


def test_raw_and_usage_are_stored(tmp_db):
    _save("A", raw_json='{"k": 1}', usage_json='{"calls": 5}')
    row = history.list_recent()[0]
    assert row["raw_json"] == '{"k": 1}' and row["usage_json"] == '{"calls": 5}'


def test_old_database_is_migrated(tmp_path):
    """A DB created before raw_json/usage_json existed must keep working."""
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE evaluations (id INTEGER PRIMARY KEY AUTOINCREMENT, product_name TEXT NOT NULL,"
            " category TEXT, price_usd REAL, buy_url TEXT, confidence_score INTEGER NOT NULL,"
            " hype_potential_analysis TEXT, verdict_json TEXT, evaluated_at TEXT NOT NULL,"
            " outcome TEXT NOT NULL DEFAULT 'untested', outcome_updated_at TEXT, outcome_notes TEXT)"
        )
        conn.execute("INSERT INTO evaluations (product_name, confidence_score, evaluated_at)"
                     " VALUES ('legacy', 88, '2026-01-01T00:00:00+00:00')")
    history.set_db_path(path)
    try:
        history.init_db()
        history.init_db()  # idempotent
        assert history.list_recent()[0]["product_name"] == "legacy"
        _save("new", raw_json="{}")
    finally:
        history.set_db_path(None)


def test_old_rows_default_to_the_committee_stage(tmp_path):
    path = tmp_path / "old2.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE evaluations (id INTEGER PRIMARY KEY AUTOINCREMENT, product_name TEXT NOT NULL,"
            " category TEXT, price_usd REAL, buy_url TEXT, confidence_score INTEGER NOT NULL,"
            " hype_potential_analysis TEXT, verdict_json TEXT, evaluated_at TEXT NOT NULL,"
            " outcome TEXT NOT NULL DEFAULT 'untested', outcome_updated_at TEXT, outcome_notes TEXT)"
        )
        conn.execute("INSERT INTO evaluations (product_name, confidence_score, evaluated_at)"
                     " VALUES ('legacy', 88, '2026-01-01T00:00:00+00:00')")
    history.set_db_path(path)
    try:
        history.init_db()
        assert history.list_recent()[0]["stage"] == "committee"
    finally:
        history.set_db_path(None)


def test_eliminated_stats_count_the_eliminators_misses(tmp_db):
    win = _save("Win", 90)
    low = _save("LowScore", 50)
    pre = history.save_evaluation("Pre", "c", 1.0, "u", 0, "", None, stage="prescreen",
                                  reject_reasons='["Low rating"]')
    history.update_outcome(win, "sold_well")
    history.update_outcome(low, "sold_well")      # eliminated by the committee, but it sold
    history.update_outcome(pre, "sold_poorly")    # eliminated by rules, and it did not sell
    s = history.get_calibration_stats()
    assert (s["eliminated_tested"], s["eliminated_sold_well"]) == (2, 1)
    assert (s["tested_count"], s["sold_well_count"]) == (1, 1)   # winner stats unaffected


def test_list_labeled_can_exclude_prescreen_rows(tmp_db):
    a = _save("A", 90)
    pre = history.save_evaluation("Pre", "c", 1.0, "u", 0, "", None, stage="prescreen")
    history.update_outcome(a, "sold_well")
    history.update_outcome(pre, "sold_well")
    assert len(history.list_labeled()) == 2
    assert [r["product_name"] for r in history.list_labeled(committee_only=True)] == ["A"]
