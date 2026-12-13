"""
history.py
Evaluation history + feedback loop (SQLite, stdlib only).

1. DEDUP: a product evaluated recently is not re-run through the whole
   committee -- the stored verdict is reused (saves time and LLM spend).
2. CALIBRATION: when you mark a product "sold well" / "sold poorly", the
   outcome is stored so the hit rate of high-scoring picks can be measured
   against reality instead of assumed.
3. EVAL DATA: raw input and LLM usage are stored alongside each verdict so
   evaluate.py can later re-run a baseline on the same inputs.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional

from config import get_config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    product_name TEXT NOT NULL,
    category TEXT,
    price_usd REAL,
    buy_url TEXT,
    confidence_score INTEGER NOT NULL,
    hype_potential_analysis TEXT,
    verdict_json TEXT,
    evaluated_at TEXT NOT NULL,
    outcome TEXT NOT NULL DEFAULT 'untested',
    outcome_updated_at TEXT,
    outcome_notes TEXT,
    raw_json TEXT,
    usage_json TEXT,
    stage TEXT DEFAULT 'committee',
    reject_reasons TEXT
);
CREATE INDEX IF NOT EXISTS idx_product_name ON evaluations(product_name);
"""

# Columns added after the first release; added automatically to old databases.
_MIGRATIONS = {
    "raw_json": "TEXT",
    "usage_json": "TEXT",
    "stage": "TEXT DEFAULT 'committee'",
    "reject_reasons": "TEXT",
}

_db_override: Optional[Path] = None


def set_db_path(path: Optional[Path]) -> None:
    """Point history at another database file (demo mode, tests). None resets."""
    global _db_override
    _db_override = Path(path) if path else None


def get_db_path() -> Path:
    return _db_override or get_config().db_path


def _connect() -> sqlite3.Connection:
    path = get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = _connect()
    try:
        conn.executescript(_SCHEMA)
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(evaluations)")}
        for column, coltype in _MIGRATIONS.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE evaluations ADD COLUMN {column} {coltype}")
        conn.commit()
    finally:
        conn.close()


def find_recent_evaluation(product_name: str, within_days: Optional[int] = None) -> Optional[dict]:
    """Latest evaluation of this product within N days (dedup), else None."""
    days = within_days if within_days is not None else get_config().dedup_days
    conn = _connect()
    try:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        row = conn.execute(
            "SELECT * FROM evaluations WHERE product_name = ? AND evaluated_at >= ? "
            "ORDER BY evaluated_at DESC LIMIT 1",
            (product_name, cutoff),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def save_evaluation(
    product_name: str,
    category: str,
    price_usd: Optional[float],
    buy_url: Optional[str],
    confidence_score: int,
    hype_potential_analysis: str,
    verdict_json: Optional[str],
    raw_json: Optional[str] = None,
    usage_json: Optional[str] = None,
    stage: str = "committee",
    reject_reasons: Optional[str] = None,
) -> int:
    """Stores EVERY evaluated product (not just winners) so we can later ask
    whether low-scored products were missed opportunities."""
    conn = _connect()
    try:
        cur = conn.execute(
            """INSERT INTO evaluations
               (product_name, category, price_usd, buy_url, confidence_score,
                hype_potential_analysis, verdict_json, evaluated_at, raw_json, usage_json,
                stage, reject_reasons)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                product_name, category, price_usd, buy_url, confidence_score,
                hype_potential_analysis, verdict_json,
                datetime.now(timezone.utc).isoformat(), raw_json, usage_json,
                stage, reject_reasons,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def update_outcome(evaluation_id: int, outcome: str, notes: Optional[str] = None) -> bool:
    """outcome: 'sold_well' | 'sold_poorly' | 'not_tested' | 'untested'"""
    conn = _connect()
    try:
        cur = conn.execute(
            "UPDATE evaluations SET outcome = ?, outcome_notes = ?, outcome_updated_at = ? "
            "WHERE id = ?",
            (outcome, notes, datetime.now(timezone.utc).isoformat(), evaluation_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def get_calibration_stats() -> dict:
    """Of the products scored at/above the winner threshold, how many were
    tested and how many actually sold. With few tests the rate is noise, so
    `reliable` is False below the configured minimum."""
    cfg = get_config()
    thr = cfg.winner_threshold
    conn = _connect()
    try:
        total = conn.execute(
            "SELECT COUNT(*) AS c FROM evaluations WHERE confidence_score >= ?", (thr,)
        ).fetchone()["c"]
        tested = conn.execute(
            "SELECT COUNT(*) AS c FROM evaluations "
            "WHERE confidence_score >= ? AND outcome IN ('sold_well','sold_poorly')", (thr,)
        ).fetchone()["c"]
        sold_well = conn.execute(
            "SELECT COUNT(*) AS c FROM evaluations "
            "WHERE confidence_score >= ? AND outcome = 'sold_well'", (thr,)
        ).fetchone()["c"]
        # The eliminator's misses: products it rejected (pre-screen or committee
        # score below the threshold) that you tested anyway and that sold well.
        elim_tested = conn.execute(
            "SELECT COUNT(*) AS c FROM evaluations "
            "WHERE confidence_score < ? AND outcome IN ('sold_well','sold_poorly')", (thr,)
        ).fetchone()["c"]
        elim_sold_well = conn.execute(
            "SELECT COUNT(*) AS c FROM evaluations "
            "WHERE confidence_score < ? AND outcome = 'sold_well'", (thr,)
        ).fetchone()["c"]

        return {
            "total_winners_ever": total,
            "tested_count": tested,
            "sold_well_count": sold_well,
            "hit_rate_pct": round(sold_well / tested * 100, 1) if tested > 0 else None,
            "reliable": tested >= cfg.min_tests_for_calibration,
            "eliminated_tested": elim_tested,
            "eliminated_sold_well": elim_sold_well,
        }
    finally:
        conn.close()


def list_recent(limit: int = 100) -> List[dict]:
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT * FROM evaluations ORDER BY evaluated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def list_labeled(committee_only: bool = False) -> List[dict]:
    """All evaluations with a real outcome (sold_well / sold_poorly): the
    ground-truth set used by evaluate.py. With committee_only=True, products
    eliminated by the pre-screen (which never got a committee score) are left out."""
    conn = _connect()
    try:
        extra = " AND COALESCE(stage, 'committee') = 'committee'" if committee_only else ""
        rows = conn.execute(
            "SELECT * FROM evaluations WHERE outcome IN ('sold_well','sold_poorly')"
            + extra + " ORDER BY evaluated_at"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
