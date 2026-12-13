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
import dataclasses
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
from prescreen import apply_prescreen

logger = logging.getLogger("hype_committee")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run the Hype Dropshipping Committee")
    p.add_argument("--demo", action="store_true",
                   help="Run on bundled SAMPLE data with replayed LLM answers -- no API key, "
                        "no network. Uses a separate demo database.")
    p.add_argument("--input", type=str, default=None,
                   help="Path to a JSON file of candidate products (list of RawProductData)")
    p.add_argument("--backend", choices=["anthropic", "local", "gemini"], default="anthropic",
                   help="'anthropic' = Claude API; 'local' = any OpenAI-compatible server "
                        "(Ollama, llama.cpp, vLLM, LM Studio, ...); 'gemini' = Google Gemini API "
                        "(needs GEMINI_API_KEY and --model; has a rate-limited free tier)")
    p.add_argument("--workers", type=int, default=None, metavar="N",
                   help="Products evaluated in parallel (default 4; 1 with --backend gemini so the "
                        "free tier's rate limits are respected)")
    p.add_argument("--model", type=str, default=None,
                   help="Model for the text agents (default from config: Claude Sonnet / llama3.1)")
    p.add_argument("--vision-model", type=str, default=None,
                   help="Separate vision model for the AI-Content Matchmaker (e.g. llama3.2-vision). "
                        "If omitted, --model is used and image analysis is skipped unless its "
                        "name suggests vision support.")
    p.add_argument("--base-url", type=str, default=None,
                   help="OpenAI-compatible base URL (only with --backend local)")
    p.add_argument("--top", type=int, default=None, metavar="N",
                   help="Keep only the N best-scoring products on the shortlist (the rest are "
                        "listed as eliminated). Default: every product at/above the threshold.")
    p.add_argument("--no-prescreen", action="store_true",
                   help="Disable the cheap rule-based pre-screen and send every candidate "
                        "through the LLM committee")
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
) -> Tuple[List[RawProductData], List[Tuple[CommitteeRunResult, int, str]], Dict[str, dict]]:
    """Dedup: products evaluated by the committee within `dedup_days` reuse the
    stored verdict instead of re-running it. Recent pre-screen rejections are
    returned separately (by name) so a rerun doesn't insert duplicate history rows."""
    to_check: List[RawProductData] = []
    cached: List[Tuple[CommitteeRunResult, int, str]] = []
    recent_prescreen: Dict[str, dict] = {}
    for p in products:
        row = history.find_recent_evaluation(p.product_name, within_days=dedup_days)
        if row and (row.get("stage") or "committee") == "prescreen":
            recent_prescreen[p.product_name] = row
        elif row and row.get("verdict_json"):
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
        to_check.append(p)
    return to_check, cached, recent_prescreen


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
        try:
            llm = make_llm(args.backend, args.model, args.base_url)
            vision_llm = (
                make_llm(args.backend, args.vision_model, args.base_url) if args.vision_model else None
            )
        except ValueError as e:
            print(f"ERROR: {e}")
            return 1

    committee = HypeDropshippingCommittee(llm=llm, vision_llm=vision_llm)
    history.init_db()

    products = fetch_products(args, cfg, llm)
    if not products:
        print("No products found. Check your input / scraper setup or try --demo.")
        return 1

    if args.no_prescreen:
        cfg = dataclasses.replace(cfg, prescreen_enabled=False)

    to_check, cached, recent_prescreen = split_cached(products, cfg.dedup_days)

    # Stage 1: cheap rule-based pre-screen (no LLM)
    to_evaluate, rejected = apply_prescreen(to_check, cfg)
    if rejected:
        print(f"Pre-screen: {len(rejected)} of {len(to_check)} candidates eliminated by hard rules "
              f"(no LLM time spent on them).")

    # Stage 2: LLM committee on the survivors
    workers = args.workers or (1 if args.backend == "gemini" else None)
    new_results = committee.evaluate_batch(to_evaluate, max_workers=workers) if to_evaluate else []

    failed = len(to_evaluate) - len(new_results)
    if failed:
        print(f"WARNING: {failed} of {len(to_evaluate)} products failed to evaluate (see errors above).")
    if to_evaluate and not cached and not new_results:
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

    # Pre-screened products are stored too, so you can mark one "sold well" if you
    # tried it anyway -- that is how the eliminator's misses get measured.
    prescreened = []
    for raw, reasons in rejected:
        texts = [r.reason for r in reasons]
        prescreened.append((raw, texts))
        row = recent_prescreen.get(raw.product_name)
        if row:
            history_ids[raw.product_name] = row["id"]
            outcomes[raw.product_name] = row.get("outcome", "untested")
        else:
            history_ids[raw.product_name] = history.save_evaluation(
                product_name=raw.product_name, category=raw.category,
                price_usd=raw.price_usd, buy_url=raw.notes,
                confidence_score=0, hype_potential_analysis="", verdict_json=None,
                raw_json=raw.model_dump_json(), stage="prescreen",
                reject_reasons=json.dumps(texts),
            )

    results = [r for r, _, _ in cached] + new_results
    lookup = {p.product_name: p for p in products}
    payload = dashboard.build_payload(
        results, lookup, history_ids, outcomes,
        threshold=cfg.winner_threshold,
        calibration=history.get_calibration_stats(),
        prescreened=prescreened,
        top_n=args.top,
        demo=args.demo,
    )

    cfg.dashboard_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg.dashboard_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    shortlisted_names = {p["product_name"] for p in payload["products"]}
    winners = sorted(
        (r for r in results if r.verdict.product_name in shortlisted_names),
        key=lambda r: -r.verdict.confidence_score,
    )
    if not args.demo:
        write_winners_txt(winners)

    fn, t = payload["funnel"], payload["run_totals"]
    print(f"\nDone. Funnel: {fn['scanned']} scanned -> {fn['prescreened_out']} pre-screened out "
          f"-> {fn['evaluated']} evaluated -> {fn['shortlisted']} shortlisted "
          f"(threshold {cfg.winner_threshold}" + (f", top {args.top}" if args.top else "") + ").")
    print(f"LLM usage this run: {t['calls']} calls"
          + (f", {t['total_tokens']} tokens" if t["tokens_reported"] else "")
          + f", {t['wall_time_s']}s of committee time ({len(new_results)} new, {len(cached)} cached).")
    print(f"Dashboard data: {cfg.dashboard_path}")
    print("View it with:  python webapp/app.py   ->  http://127.0.0.1:5000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
