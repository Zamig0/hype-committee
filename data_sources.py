"""
data_sources.py
Pluggable interfaces for feeding the committee with candidate products.

This boilerplate deliberately does NOT include live scraping code for
TikTok, Pinterest, Amazon, or AliExpress: those platforms restrict
automated scraping in their Terms of Service, and the right integration
path differs a lot by use case (official APIs, licensed data vendors like
Apify/Exploding Topics/Jungle Scout, your own analytics warehouse, etc.).

Instead, this file defines a small `DataSource` interface plus an example
`StaticJSONDataSource` you can use immediately (load candidates from a JSON
file you already have), and a `CompositeDataSource` for merging several
sources. Wire in your own real implementations (calling whatever official
API or licensed data provider you use) by subclassing `DataSource`.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import logging
import os
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, List, Optional
from urllib.parse import urlencode

import requests
from bs4 import BeautifulSoup

from meta_ads import check_meta_ads
from models import RawProductData, ReviewSummary, SocialEngagement

logger = logging.getLogger("hype_committee")


class DataSource(ABC):
    """Implement this against your real (ToS-compliant) data provider."""

    @abstractmethod
    def fetch_candidates(self) -> List[RawProductData]:
        """Return a batch of candidate products as RawProductData."""
        raise NotImplementedError


class StaticJSONDataSource(DataSource):
    """Loads pre-scraped/pre-exported candidate data from a local JSON file.

    Expected file format: a JSON list of objects matching RawProductData's
    schema. This is the easiest way to plug in exports from a licensed
    trend-data vendor or your own internal scraping pipeline.
    """

    def __init__(self, json_path: str | Path):
        self.json_path = Path(json_path)

    def fetch_candidates(self) -> List[RawProductData]:
        with open(self.json_path, "r", encoding="utf-8") as f:
            raw_list = json.load(f)
        return [RawProductData.model_validate(item) for item in raw_list]


class CompositeDataSource(DataSource):
    """Merges candidates from multiple sources into one list."""

    def __init__(self, sources: Iterable[DataSource]):
        self.sources = list(sources)

    def fetch_candidates(self) -> List[RawProductData]:
        merged: List[RawProductData] = []
        for source in self.sources:
            merged.extend(source.fetch_candidates())
        return merged


# --------------------------------------------------------------------------- #
# Example: what a real integration stub looks like (not implemented).
# Fill in `fetch_candidates` using the provider's official API/SDK.
# --------------------------------------------------------------------------- #

class AmazonMoversAndShakersSource(DataSource):
    """Example stub -- wire this to Amazon's Product Advertising API (PA-API)
    or a licensed data vendor. Do not scrape Amazon directly; it violates
    their Terms of Service."""

    def __init__(self, api_client=None):
        self.api_client = api_client  # e.g. an authenticated PA-API client

    def fetch_candidates(self) -> List[RawProductData]:
        raise NotImplementedError(
            "Wire this up to Amazon's Product Advertising API (PA-API) or a "
            "licensed data vendor and map results into RawProductData."
        )


class TikTokTrendSource(DataSource):
    """Example stub -- wire this to TikTok's official Research API / Commercial
    Content API, or a licensed social-listening vendor (e.g. Exploding
    Topics, Trend.io). Do not scrape TikTok directly; it violates their
    Terms of Service."""

    def __init__(self, api_client=None):
        self.api_client = api_client

    def fetch_candidates(self) -> List[RawProductData]:
        raise NotImplementedError(
            "Wire this up to TikTok's official Research/Commercial Content "
            "API or a licensed social-listening vendor and map results into "
            "RawProductData."
        )


class AliExpressScraperSource(DataSource):
    """Scans AliExpress "new / potential" listings through ScraperAPI, pre-filters
    them by title with an LLM (the gatekeeper), and collects REAL signals for the
    products that pass:

    1. Order count, average rating, review count (product detail page)
    2. Saturation proxy: how many results a search for the same title returns
    3. Complaint patterns: how often phrases like "arrived damaged" or
       "different from photo" appear in the review/page text
    4. Google Trends growth rate (pytrends, an unofficial but widely used
       free library)

    Why so many stages?
    - Listing (search) page: cheap and fast, only gives title/price/image.
    - Detail page + saturation search: more expensive (ScraperAPI render=true
      credits), so they are fetched ONLY for candidates that pass the
      gatekeeper (is_worth_evaluating).
    - Google Trends: Google rate-limits aggressively, so lookups run serially
      with sleeps and have their own cap (max_trend_lookups), because they are
      even slower than the detail fetches.

    Honesty note: we do NOT invent fake "social_engagement" data from
    platforms like TikTok/Pinterest. total_orders_sold, similar_listings_count
    and complaint_signal_counts are all numbers actually read from the page.
    Google Trends data is real public data (not estimated), but because the
    product title is reduced to a short keyword the result can occasionally be
    irrelevant or noisy, so the agent prompts must treat it as "an extra
    signal", not as certain (see prompts/).
    """

    # AliExpress generates hashed CSS class names at build time that can change
    # at any moment. Instead of relying on them, we search the visible page text
    # with regexes for patterns like "1,234 orders" / "4.8 out of 5", which
    # usually keeps working even when class names change.
    _ORDERS_PATTERNS = [
        re.compile(r"([\d,]+)\+?\s*(?:orders|sold)", re.IGNORECASE),
    ]
    _REVIEW_COUNT_PATTERNS = [
        re.compile(r"([\d,]+)\s*Reviews?", re.IGNORECASE),
    ]
    _RATING_PATTERNS = [
        re.compile(r"(\d\.\d)\s*(?:out of 5|/\s*5|stars)", re.IGNORECASE),
    ]
    _RESULT_COUNT_PATTERNS = [
        re.compile(r"([\d,]+)\+?\s*(?:results|items found)", re.IGNORECASE),
    ]

    # Complaint patterns grouped by category -- add new patterns here, no other
    # code change is needed.
    _COMPLAINT_KEYWORDS = {
        "not_as_described": [
            r"different from (the )?photo", r"not as described", r"doesn'?t look like",
        ],
        "quality_issues": [
            r"broke after", r"stopped working", r"cheap material", r"poor quality",
            r"fell apart", r"low quality",
        ],
        "shipping_issues": [
            r"took forever", r"never arrived", r"long shipping", r"lost (my )?package",
            r"shipping (was |is )?slow",
        ],
        "damaged": [
            r"arrived damaged", r"arrived broken", r"box was damaged",
            r"damaged (in transit|package)",
        ],
    }

    def __init__(
        self,
        search_urls: List[str],
        api_key: str = None,
        llm=None,
        max_cards_per_category: int = 8,
        fetch_details: bool = True,
        max_detail_fetches: int = 25,
        detail_workers: int = 4,
        check_saturation: bool = True,
        check_trends: bool = True,
        max_trend_lookups: int = 15,
        trend_request_delay_sec: float = 1.5,
        check_meta_ads: bool = True,
        max_meta_ads_lookups: int = 15,
        debug: bool = False,
        debug_dir: str = "scrape_debug",
    ):
        self.api_key = api_key or os.environ.get("SCRAPER_API_KEY")
        self.search_urls = search_urls
        self.llm = llm  # e.g. Qwen 2.5 / Llama -- used for the gatekeeper filter
        self.max_cards_per_category = max_cards_per_category
        self.fetch_details = fetch_details
        self.max_detail_fetches = max_detail_fetches
        self.detail_workers = detail_workers
        self.check_saturation = check_saturation
        self.check_trends = check_trends
        self.max_trend_lookups = max_trend_lookups
        self.trend_request_delay_sec = trend_request_delay_sec
        self.check_meta_ads = check_meta_ads
        self.max_meta_ads_lookups = max_meta_ads_lookups
        self.debug = debug
        self.debug_dir = debug_dir
        if not self.api_key:
            raise ValueError("ScraperAPI key is missing!")
        if self.debug:
            os.makedirs(self.debug_dir, exist_ok=True)

    # ------------------------------------------------------------------ #
    # LLM gatekeeper
    # ------------------------------------------------------------------ #

    def is_worth_evaluating(self, title: str) -> bool:
        """Gatekeeper: is the product title boring or promising?"""
        if not self.llm:
            return True  # no LLM configured: let everything through

        prompt = (
            f"You are a dropshipping product filter. Look at this product title: '{title}'\n\n"
            "If this is a mundane, boring, or ordinary everyday item (like USB cables, basic adapters, plain phone cases, screws, generic tools, replacement parts), reply with exactly the word 'NO'.\n"
            "If it sounds like a unique, aesthetic, novelty, or highly engaging product (like cyberpunk decor, ambient lighting, aesthetic jewelry, cool gadgets), reply with exactly the word 'YES'.\n"
            "OUTPUT ONLY THE WORD 'YES' OR 'NO'. Do not explain."
        )

        try:
            answer = self.llm.text_call("", prompt, max_tokens=5, label="gatekeeper").strip().upper()
            return "YES" in answer
        except Exception as e:
            logger.error(f"Gatekeeper pre-filter failed: {e}")
            return True  # on error don't drop the product, let the committee decide

    # ------------------------------------------------------------------ #
    # ScraperAPI helpers
    # ------------------------------------------------------------------ #

    def _scraperapi_get(self, target_url: str, render: bool = True, timeout: int = 60):
        payload = {
            'api_key': self.api_key,
            'url': target_url,
            'render': 'true' if render else 'false',
            'country_code': 'us',
        }
        response = requests.get('http://api.scraperapi.com', params=payload, timeout=timeout)
        response.raise_for_status()
        return response

    @staticmethod
    def _parse_int(text: str) -> Optional[int]:
        if not text:
            return None
        digits = text.replace(",", "").strip()
        return int(digits) if digits.isdigit() else None

    def _scan_complaints(self, page_text: str) -> dict:
        """Counts complaint patterns. An empty dict means no complaints were found
        (not an error -- it genuinely means there is no signal)."""
        hits = {}
        for category, patterns in self._COMPLAINT_KEYWORDS.items():
            count = 0
            for pat in patterns:
                count += len(re.findall(pat, page_text, re.IGNORECASE))
            if count > 0:
                hits[category] = count
        return hits

    def _extract_detail_signals(self, html: str, debug_name: str = "") -> dict:
        """Extracts real signals from a product detail page's HTML.
        Regex based -- usually keeps working even if CSS classes break, because
        it looks at visible text patterns ("1,234 orders", "4.8 out of 5")
        rather than class names."""
        signals = {
            "orders_sold": None,
            "rating": None,
            "review_count": None,
            "complaint_signal_counts": {},
        }
        try:
            soup = BeautifulSoup(html, "html.parser")
            page_text = soup.get_text(" ", strip=True)

            for pattern in self._ORDERS_PATTERNS:
                m = pattern.search(page_text)
                if m:
                    signals["orders_sold"] = self._parse_int(m.group(1))
                    break

            for pattern in self._REVIEW_COUNT_PATTERNS:
                m = pattern.search(page_text)
                if m:
                    signals["review_count"] = self._parse_int(m.group(1))
                    break

            for pattern in self._RATING_PATTERNS:
                m = pattern.search(page_text)
                if m:
                    signals["rating"] = float(m.group(1))
                    break

            signals["complaint_signal_counts"] = self._scan_complaints(page_text)

        except Exception as e:
            logger.warning(f"Detail page parsing failed: {e}")

        if self.debug and debug_name:
            debug_path = os.path.join(self.debug_dir, f"{debug_name}.html")
            try:
                with open(debug_path, "w", encoding="utf-8") as f:
                    f.write(html)
                logger.info(
                    f"[debug] Raw HTML saved: {debug_path} "
                    f"(if the regex patterns miss, inspect the real text here and "
                    f"update _ORDERS_PATTERNS / _REVIEW_COUNT_PATTERNS / "
                    f"_RATING_PATTERNS / _COMPLAINT_KEYWORDS)"
                )
            except Exception as e:
                logger.warning(f"[debug] Could not save HTML: {e}")

        return signals

    def _check_saturation(self, title: str) -> Optional[int]:
        """Runs a broad search for the same title and counts the results -- a
        rough but real saturation proxy. It first looks for text like
        'N results' on the page; if that is missing it falls back to the number
        of product cards returned (a rough lower bound)."""
        try:
            search_url = f"https://www.aliexpress.com/wholesale?{urlencode({'SearchText': title})}"
            response = self._scraperapi_get(search_url, render=True)
            soup = BeautifulSoup(response.text, "html.parser")
            page_text = soup.get_text(" ", strip=True)

            for pattern in self._RESULT_COUNT_PATTERNS:
                m = pattern.search(page_text)
                if m:
                    return self._parse_int(m.group(1))

            cards = soup.select('div.search-item-card-wrapper-gallery')
            return len(cards) if cards else None
        except Exception as e:
            logger.warning(f"Saturation check failed ({title}): {e}")
            return None

    def _fetch_trend_growth(self, title: str) -> Optional[SocialEngagement]:
        """Fetches the real search-volume growth rate from Google Trends.
        pytrends is an unofficial library and Google rate-limits aggressively,
        so this method is called SERIALLY (not in parallel) with a sleep between
        calls (see fetch_candidates)."""
        try:
            from pytrends.request import TrendReq  # lazy import: pip install pytrends
        except ImportError:
            logger.warning("pytrends is not installed (pip install pytrends) -- skipping trend data.")
            return None

        try:
            # The full product title is usually too specific/noisy for Trends,
            # so we reduce it to the first few meaningful words.
            keyword = " ".join(title.split()[:4])
            pytrends = TrendReq(hl="en-US", tz=360)
            pytrends.build_payload([keyword], timeframe="today 1-m", geo="US")
            df = pytrends.interest_over_time()

            if df.empty or keyword not in df.columns or len(df) < 14:
                return None

            series = df[keyword]
            last_7 = series.iloc[-7:].mean()
            prev_7 = series.iloc[-14:-7].mean()
            growth_pct = round(((last_7 - prev_7) / prev_7) * 100, 1) if prev_7 > 0 else None

            return SocialEngagement(
                platform="google_trends",
                hashtag_or_tag=keyword,
                view_count=int(series.iloc[-1]),  # Google Trends' 0-100 interest index
                growth_rate_7d_pct=growth_pct,     # last-7-day average vs previous-7-day average
            )
        except Exception as e:
            logger.warning(f"Google Trends query failed ({title}): {e}")
            return None

    def _fetch_detail_signals(self, product_url: str, debug_name: str = "") -> dict:
        try:
            response = self._scraperapi_get(product_url, render=True)
            return self._extract_detail_signals(response.text, debug_name=debug_name)
        except Exception as e:
            logger.warning(f"Could not fetch detail page ({product_url}): {e}")
            return {"orders_sold": None, "rating": None, "review_count": None, "complaint_signal_counts": {}}

    def _enrich_candidate_network(self, c: dict) -> dict:
        """Runs the detail-page fetch plus the (optional) saturation check for one
        candidate -- candidates run in parallel inside a ThreadPoolExecutor, while
        the two requests within one candidate run serially."""
        signals = self._fetch_detail_signals(
            c["product_url"],
            debug_name=re.sub(r"[^a-zA-Z0-9]+", "_", c["title"])[:60],
        )
        if self.check_saturation:
            signals["similar_listings_count"] = self._check_saturation(c["title"])
        else:
            signals["similar_listings_count"] = None
        return signals

    # ------------------------------------------------------------------ #
    # Main flow
    # ------------------------------------------------------------------ #

    def _parse_listing_page(self, target_url: str) -> List[dict]:
        """Extracts raw candidate cards from a listing (search) page (the
        gatekeeper filter has not been applied yet and there is no detail data)."""
        candidates = []
        logger.info(f"Scanning via ScraperAPI: {target_url}")

        try:
            response = self._scraperapi_get(target_url, render=True)
            soup = BeautifulSoup(response.text, 'html.parser')
            product_cards = soup.select('div.search-item-card-wrapper-gallery')

            if not product_cards:
                logger.warning(
                    "No products found on the page; the CSS classes may have changed. "
                    "Run with debug=True and inspect the HTML saved in scrape_debug/."
                )
                return candidates

            for card in product_cards[: self.max_cards_per_category]:
                title_elem = card.select_one('h3')
                title = title_elem.text.strip() if title_elem else "Unknown Title"

                link_elem = card.select_one('a')
                product_url = "https:" + link_elem.get('href') if link_elem and link_elem.get('href') else None

                price_elem = card.select_one('.multi--price-sale--U-S0jtj')
                price_str = price_elem.text.strip().replace('$', '').replace(',', '') if price_elem else "0"
                price_usd = float(price_str) if price_str.replace('.', '', 1).isdigit() else 0.0

                img_elem = card.select_one('img')
                img_url = img_elem.get('src') if img_elem else ""
                if img_url and img_url.startswith('//'):
                    img_url = 'https:' + img_url

                candidates.append(
                    {
                        "title": title,
                        "product_url": product_url,
                        "price_usd": price_usd,
                        "image_url": img_url,
                    }
                )

        except Exception as e:
            logger.error(f"ScraperAPI fetch error ({target_url}): {e}")

        return candidates

    def fetch_candidates(self) -> List[RawProductData]:
        # --- Stage 1: scan every category page and run it through the gatekeeper ---
        qualified: List[dict] = []
        for target_url in self.search_urls:
            for cand in self._parse_listing_page(target_url):
                if not self.is_worth_evaluating(cand["title"]):
                    logger.info(f"Boring product filtered out: {cand['title']}")
                    continue
                logger.info(f"Product passed the gatekeeper: {cand['title']}")
                qualified.append(cand)

        if not self.fetch_details:
            return [
                RawProductData(
                    product_name=c["title"],
                    source_platform="aliexpress",
                    category="Discovered (Needs categorization)",
                    description=c["title"],
                    price_usd=c["price_usd"],
                    image_urls=[c["image_url"]] if c["image_url"] else [],
                    notes=c["product_url"] or "No link",
                )
                for c in qualified
            ]

        # --- Stage 2: detail page + saturation, only for gatekeeper survivors
        #     (parallel and capped -- this is the part that consumes ScraperAPI credits) ---
        to_enrich = [c for c in qualified if c["product_url"]][: self.max_detail_fetches]
        if len(qualified) > len(to_enrich):
            logger.info(
                f"Hit max_detail_fetches={self.max_detail_fetches}; "
                f"{len(qualified) - len(to_enrich)} products will continue without detail data."
            )

        detail_results: dict = {}
        with cf.ThreadPoolExecutor(max_workers=self.detail_workers) as executor:
            future_map = {
                executor.submit(self._enrich_candidate_network, c): c["product_url"]
                for c in to_enrich
            }
            for future in cf.as_completed(future_map):
                url = future_map[future]
                try:
                    detail_results[url] = future.result()
                except Exception as e:
                    logger.warning(f"Could not get detail signals ({url}): {e}")
                    detail_results[url] = {
                        "orders_sold": None, "rating": None, "review_count": None,
                        "complaint_signal_counts": {}, "similar_listings_count": None,
                    }

        # --- Stage 3: Google Trends (SERIAL with delays to avoid rate limits;
        #     has its own cap because it is slower) ---
        trend_results: dict = {}
        if self.check_trends:
            trend_candidates = to_enrich[: self.max_trend_lookups]
            for c in trend_candidates:
                trend_results[c["title"]] = self._fetch_trend_growth(c["title"])
                time.sleep(self.trend_request_delay_sec)

        # --- Stage 4: Meta Ad Library check (silently skipped without a token) ---
        meta_ads_results: dict = {}
        if self.check_meta_ads:
            meta_candidates = to_enrich[: self.max_meta_ads_lookups]
            for c in meta_candidates:
                meta_ads_results[c["title"]] = check_meta_ads(c["title"])

        # --- Convert results to RawProductData ---
        final_products: List[RawProductData] = []
        for c in qualified:
            signals = detail_results.get(c["product_url"], {})
            review_summaries = []
            if signals.get("rating") is not None or signals.get("review_count") is not None:
                review_summaries.append(
                    ReviewSummary(
                        source="aliexpress",
                        average_rating=signals.get("rating"),
                        review_count=signals.get("review_count"),
                    )
                )

            social_engagement = []
            trend_signal = trend_results.get(c["title"])
            if trend_signal:
                social_engagement.append(trend_signal)

            complaint_counts = signals.get("complaint_signal_counts") or {}
            meta_signal = meta_ads_results.get(c["title"]) or {}

            final_products.append(
                RawProductData(
                    product_name=c["title"],
                    source_platform="aliexpress",
                    category="Discovered (Needs categorization)",
                    description=c["title"],
                    price_usd=c["price_usd"],
                    image_urls=[c["image_url"]] if c["image_url"] else [],
                    review_summaries=review_summaries,
                    social_engagement=social_engagement,
                    total_orders_sold=signals.get("orders_sold"),
                    similar_listings_count=signals.get("similar_listings_count"),
                    complaint_signal_counts=complaint_counts or None,
                    meta_ads_found=meta_signal.get("ads_found"),
                    meta_ads_active=meta_signal.get("ads_active"),
                    meta_ads_longest_running_days=meta_signal.get("longest_running_days"),
                    notes=c["product_url"] or "No link",
                )
            )

        return final_products