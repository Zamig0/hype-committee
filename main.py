"""
main.py
Entry point for the Hype Dropshipping Evaluation Committee.

    python main.py --demo                    # no keys, no network: replays sample data
    python main.py --input candidates.json   # evaluate your own JSON export
    python main.py                           # scan AliExpress (needs SCRAPER_API_KEY)

`candidates.json` is a list of objects matching RawProductData (models.py).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Dict, List, Tuple

import dashboard
import history
from config import Config, get_config
from data_sources import StaticJSONDataSource
from llm import make_llm
from models import CommitteeVerdict, RawProductData
from orchestrator import CommitteeRunResult, HypeDropshippingCommittee

logger = logging.getLogger("hype_committee")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Hype Dropshipping Committee")
    p.add_argument("--demo", action="store_true",
                   help="Run on bundled SAMPLE data with replayed LLM answers -- no API key, "
                        "no network. Uses a separate demo database.")
    p.add_argument("--input", type=str, default=None,
                   help="Path to a JSON file of candidate products (list of RawProductData)")
    p.add_argument("--backend", choices=["anthropic", "local"], default="anthropic",
                   help="'anthropic' = Claude API; 'local' = any OpenAI-compatible server "
                        "(Ollama, llama.cpp, vLLM, LM Studio, ...)")
    p.add_argument("--model", type=str, default=None,
                   help="Model for the text agents (default from config: Claude Sonnet / llama3.1)")
    p.add_argument("--vision-model", type=str, default=None,
                   help="Separate vision model for the AI-Content Matchmaker (e.g. llama3.2-vision). "
                        "If omitted, --model is used and image analysis is skipped unless its "
                        "name suggests vision support.")
    p.add_argument("--base-url", type=str, default=None,
                   help="OpenAI-compatible base URL (only with --backend local)")
    p.add_argument("--max-per-category", type=int, default=15,
                   help="Max raw candidates taken per category BEFORE the gatekeeper filter")
    p.add_argument("--max-detail-fetches", type=int, default=25,
                   help="How many gatekeeper-approved candidates get a detail-page + saturation check "
                        "(this is the part that consumes ScraperAPI credits)")
    p.add_argument("--max-trend-lookups", type=int, default=15,
                   help="Max products to query on Google Trends (serial, slow)")
    p.add_argument("--max-meta-ads-lookups", type=int, default=15,
                   help="Max products to query on the Meta Ad Library")
    p.add_argument("--skip-trends", action="store_true", help="Disable Google Trends lookups")
    p.add_argument("--skip-meta-ads", action="store_true", help="Disable Meta Ad Library lookups")
    return p.parse_args(argv)


def fetch_products(args: argparse.Namespace, cfg: Config, llm) -> List[RawProductData]:
    if args.demo:
        return StaticJSONDataSource(cfg.demo_dir / "products.json").fetch_candidates()
    if args.input:
        return StaticJSONDataSource(args.input).fetch_candidates()

    scraper_api_key = os.environ.get("SCRAPER_API_KEY")
    if not scraper_api_key:
        print(
            "ERROR: SCRAPER_API_KEY environment variable is not set.\n"
            "Keep the key out of the code and the repo:\n"
            "  export SCRAPER_API_KEY=your_key      (macOS/Linux)\n"
            "  set SCRAPER_API_KEY=your_key         (Windows cmd)\n"
            "Or run with --demo / --input candidates.json instead."
        )
        return []

    from data_sources import AliExpressScraperSource  # heavy deps only needed here

    source = AliExpressScraperSource(
        search_urls=list(cfg.target_urls),
        api_key=scraper_api_key,
        llm=llm,  # the gatekeeper pre-filter uses the same model
        max_cards_per_category=args.max_per_category,
        max_detail_fetches=args.max_detail_fetches,
        max_trend_lookups=args.max_trend_lookups,
        max_meta_ads_lookups=args.max_meta_ads_lookups,
        check_trends=not args.skip_trends,
        check_meta_ads=not args.skip_meta_ads,
    )
    print(
        f"Scanning AliExpress... (max {args.max_per_category} candidates per category, "
        f"max {args.max_detail_fetches} detail checks)"
    )
    return source.fetch_candidates()


def split_cached(
    products: List[RawProductData], dedup_days: int
) -> Tuple[List[RawProductData], List[Tuple[CommitteeRunResult, int, str]]]:
    """Dedup: products evaluated within `dedup_days` reuse the stored verdict
    instead of re-running the whole committee."""
    to_evaluate: List[RawProductData] = []
    cached: List[Tuple[CommitteeRunResult, int, str]] = []
    for p in products:
        row = history.find_recent_evaluation(p.product_name, within_days=dedup_days)
        if row and row.get("verdict_json"):
            try:
                verdict = CommitteeVerdict.model_validate_json(row["verdict_json"])
                cached.append((
                    CommitteeRunResult(
                        verdict=verdict,
                        trend_brief="(from cache -- not re-evaluated)",
                        metrics=None, raw=p, from_cache=True,
                    ),
                    row["id"],
                    row.get("outcome", "untested"),
                ))
                logger.info("'%s' was evaluated within %d days, using cache.", p.product_name, dedup_days)
                continue
            except Exception:
                pass  # corrupt record -> re-evaluate
        to_evaluate.append(p)
    return to_evaluate, cached


def write_winners_txt(winners: List[CommitteeRunResult], path: str = "winners.txt") -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"--- WINNERS ({len(winners)}) ---\n" + "=" * 60 + "\n\n")
        for r in winners:
            v = r.verdict
            f.write(f"PRODUCT: {v.product_name}\n")
            f.write(f"CONFIDENCE: {v.confidence_score}/100\n")
            f.write(f"LINK: {r.raw.notes if r.raw else 'n/a'}\n")
            f.write(f"WHY: {v.hype_potential_analysis}\n")
            if v.marketing_angles:
                f.write(f"VIDEO IDEA: {v.marketing_angles[0].ai_video_prompt}\n")
            f.write("-" * 60 + "\n\n")


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = get_config()

    if args.demo:
        from replay import ReplayLLMClient

        history.set_db_path(cfg.demo_db_path)
        if cfg.demo_db_path.exists():
            cfg.demo_db_path.unlink()  # deterministic demo: always start clean
        llm, vision_llm = ReplayLLMClient(cfg.demo_dir / "responses.json"), None
        print("DEMO MODE: bundled SAMPLE data + replayed (hand-written) LLM answers. "
              "Nothing here is real market data.")
    else:
        llm = make_llm(args.backend, args.model, args.base_url)
        vision_llm = (
            make_llm(args.backend, args.vision_model, args.base_url) if args.vision_model else None
        )

    committee = HypeDropshippingCommittee(llm=llm, vision_llm=vision_llm)
    history.init_db()

    products = fetch_products(args, cfg, llm)
    if not products:
        print("No products found. Check your input / scraper setup or try --demo.")
        return 1

    to_evaluate, cached = split_cached(products, cfg.dedup_days)
    new_results = committee.evaluate_batch(to_evaluate) if to_evaluate else []

    failed = len(to_evaluate) - len(new_results)
    if failed:
        print(f"WARNING: {failed} of {len(to_evaluate)} products failed to evaluate (see errors above).")
    if not cached and not new_results:
        print("ERROR: no product was evaluated successfully. "
              "Existing dashboard data was left unchanged.")
        return 2

    history_ids: Dict[str, int] = {r.verdict.product_name: hid for r, hid, _ in cached}
    outcomes: Dict[str, str] = {r.verdict.product_name: o for r, _, o in cached}
    for r in new_results:
        v = r.verdict
        history_ids[v.product_name] = history.save_evaluation(
            product_name=v.product_name,
            category=v.category,
            price_usd=r.raw.price_usd if r.raw else None,
            buy_url=r.raw.notes if r.raw else None,
            confidence_score=v.confidence_score,
            hype_potential_analysis=v.hype_potential_analysis,
            verdict_json=v.model_dump_json(),
            raw_json=r.raw.model_dump_json() if r.raw else None,
            usage_json=json.dumps(r.metrics) if r.metrics else None,
        )

    results = [r for r, _, _ in cached] + new_results
    lookup = {p.product_name: p for p in products}
    payload = dashboard.build_payload(
        results, lookup, history_ids, outcomes,
        threshold=cfg.winner_threshold,
        calibration=history.get_calibration_stats(),
        demo=args.demo,
    )

    cfg.dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.dashboard_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    winners = [r for r in results if r.verdict.confidence_score >= cfg.winner_threshold]
    if not args.demo:
        write_winners_txt(winners)

    t = payload["run_totals"]
    print(f"\nDone. {len(winners)} of {len(results)} products scored >= {cfg.winner_threshold}.")
    print(f"LLM usage this run: {t['calls']} calls"
          + (f", {t['total_tokens']} tokens" if t["tokens_reported"] else "")
          + f", {t['wall_time_s']}s of committee time ({len(new_results)} new, {len(cached)} cached).")
    print(f"Dashboard data: {cfg.dashboard_path}")
    print("View it with:  python webapp/app.py   ->  http://127.0.0.1:5000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
