"""
config.py
Single place for tunable settings. Defaults can be overridden with
environment variables (HYPE_*), which keeps tests and Docker simple.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parent

# AliExpress category pages scanned by default. Sorting parameters change
# from time to time -- open them in a browser to verify before trusting.
DEFAULT_TARGET_URLS: Tuple[str, ...] = (
    "https://www.aliexpress.com/w/wholesale-consumer-electronics.html?sortType=create_desc",
    "https://www.aliexpress.com/w/wholesale-home-appliances.html?sortType=create_desc",
    "https://www.aliexpress.com/w/wholesale-jewelry-accessories.html?sortType=create_desc",
    "https://www.aliexpress.com/w/wholesale-home-improvement.html?sortType=create_desc",
    "https://www.aliexpress.com/w/wholesale-beauty-health.html?sortType=create_desc",
    "https://www.aliexpress.com/w/wholesale-toys-hobbies.html?sortType=create_desc",
    "https://www.aliexpress.com/w/wholesale-automotive.html?sortType=create_desc",
    "https://www.aliexpress.com/w/wholesale-sports-entertainment.html?sortType=create_desc",
    # Best-seller sorted pages: products that already have real demand evidence.
    "https://www.aliexpress.com/w/wholesale-home-improvement.html?sortType=total_tranpro_desc",
    "https://www.aliexpress.com/w/wholesale-beauty-health.html?sortType=total_tranpro_desc",
)


def _env_float(name: str) -> Optional[float]:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    try:
        return int(raw) if raw not in (None, "") else default
    except ValueError:
        return default


def _env_path(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw) if raw else default


@dataclass(frozen=True)
class Config:
    # --- scoring / dedup -------------------------------------------------
    winner_threshold: int = 80          # confidence_score >= this is a "winner"
    dedup_days: int = 7                 # reuse an evaluation younger than this
    min_tests_for_calibration: int = 5  # below this the hit rate is "unreliable"

    # --- pre-screen (cheap rules applied BEFORE the LLM committee) -------
    # Each rule only fires when the data exists: a missing signal is never
    # treated as evidence against a product.
    prescreen_enabled: bool = True
    prescreen_min_rating: float = 3.8
    prescreen_min_reviews: int = 30            # rating rule needs at least this many reviews
    prescreen_max_similar_listings: int = 1000
    prescreen_max_complaint_hits: int = 15
    prescreen_min_trend_growth_pct: float = -25.0

    # --- LLM -------------------------------------------------------------
    anthropic_model: str = "claude-sonnet-4-6"
    local_model: str = "llama3.1"
    local_base_url: str = "http://localhost:11434/v1"
    max_tokens: int = 2000
    trend_brief_max_tokens: int = 600
    schema_max_retries: int = 2
    batch_workers: int = 4

    # Optional pricing (USD per 1M tokens) used ONLY to show an estimated
    # cost. Left unset on purpose: prices change, so set your own.
    price_in_per_mtok: Optional[float] = None
    price_out_per_mtok: Optional[float] = None

    # --- paths -----------------------------------------------------------
    db_path: Path = ROOT / "webapp" / "history.db"
    dashboard_path: Path = ROOT / "webapp" / "products.json"
    demo_dir: Path = ROOT / "demo"
    demo_db_path: Path = ROOT / "webapp" / "history_demo.db"

    target_urls: Tuple[str, ...] = DEFAULT_TARGET_URLS

    @classmethod
    def from_env(cls) -> "Config":
        d = cls()
        return cls(
            winner_threshold=_env_int("HYPE_WINNER_THRESHOLD", d.winner_threshold),
            dedup_days=_env_int("HYPE_DEDUP_DAYS", d.dedup_days),
            min_tests_for_calibration=_env_int(
                "HYPE_MIN_TESTS", d.min_tests_for_calibration
            ),
            price_in_per_mtok=_env_float("HYPE_PRICE_IN_PER_MTOK"),
            price_out_per_mtok=_env_float("HYPE_PRICE_OUT_PER_MTOK"),
            db_path=_env_path("HYPE_DB_PATH", d.db_path),
            dashboard_path=_env_path("HYPE_DASHBOARD_PATH", d.dashboard_path),
            demo_db_path=_env_path("HYPE_DEMO_DB_PATH", d.demo_db_path),
        )


@lru_cache(maxsize=1)
def get_config() -> Config:
    return Config.from_env()
