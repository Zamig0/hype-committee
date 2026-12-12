"""
meta_ads.py
Meta Ad Library API check -- answers "is someone actually spending money to
advertise this product, and is that ad still running?"

Why this is a valuable signal: on platforms like Meta/TikTok, ads that don't
work are shut down quickly (they lose money). An ad that has been running for a
long time is REAL evidence the advertiser finds it profitable -- not an LLM
guess, but real money out of someone's pocket.

The Meta Ad Library API is official and free (https://www.facebook.com/ads/library/api/).
It needs a Meta for Developers account + an access token. Meta's authentication
and access requirements change from time to time (identity verification is
required for the "political/issue ads" category; for ordinary commercial
product ads a simpler token is usually enough) -- check
https://www.facebook.com/ads/library/api/ for the latest requirements.

Setup:
    export META_ACCESS_TOKEN=your_access_token

Without a token this module is silently skipped (it raises no error) and the
other signals keep working unaffected.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Optional

import requests

logger = logging.getLogger("hype_committee")

_API_URL = "https://graph.facebook.com/v19.0/ads_archive"


def check_meta_ads(
    search_term: str,
    access_token: Optional[str] = None,
    country: str = "US",
    limit: int = 25,
    timeout: int = 20,
) -> Optional[dict]:
    """Searches the Meta Ad Library for ads matching the given search term.

    Returns None (no token, or the request failed -- not an error, it just
    means there is no signal) or:
        {
            "ads_found": int,
            "ads_active": int,          # still running right now (no stop date)
            "longest_running_days": int | None,
        }
    """
    token = access_token or os.environ.get("META_ACCESS_TOKEN")
    if not token:
        return None

    try:
        params = {
            "search_terms": search_term,
            "ad_type": "ALL",
            "ad_reached_countries": f'["{country}"]',
            "ad_active_status": "ALL",
            "fields": "ad_delivery_start_time,ad_delivery_stop_time,page_name",
            "limit": limit,
            "access_token": token,
        }
        response = requests.get(_API_URL, params=params, timeout=timeout)
        response.raise_for_status()
        data = response.json().get("data", [])

        if not data:
            return {"ads_found": 0, "ads_active": 0, "longest_running_days": None}

        ads_active = 0
        longest_days = 0
        now = datetime.now(timezone.utc).replace(tzinfo=None)

        for ad in data:
            start_str = ad.get("ad_delivery_start_time")
            stop_str = ad.get("ad_delivery_stop_time")

            if not stop_str:
                ads_active += 1

            if start_str:
                try:
                    start_dt = datetime.fromisoformat(start_str.replace("Z", "+00:00")).replace(tzinfo=None)
                    end_dt = (
                        datetime.fromisoformat(stop_str.replace("Z", "+00:00")).replace(tzinfo=None)
                        if stop_str else now
                    )
                    running_days = (end_dt - start_dt).days
                    longest_days = max(longest_days, running_days)
                except ValueError:
                    pass

        return {
            "ads_found": len(data),
            "ads_active": ads_active,
            "longest_running_days": longest_days if longest_days > 0 else None,
        }

    except Exception as e:
        logger.warning(f"Meta Ad Library query failed ({search_term}): {e}")
        return None
