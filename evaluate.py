"""
evaluate.py
Does the committee's score predict real sales -- and is it better than ONE prompt?

Ground truth = products you marked "sold well" / "sold poorly" in the dashboard
(stored in the history database). Nothing here is simulated unless you pass
--synthetic, which only exercises the code path and says so loudly.

    python evaluate.py                                   # committee vs reality
    python evaluate.py --baseline --backend local --model llama3.1
                                                          # + single-prompt ablation
    python evaluate.py --out docs/EVAL_RESULTS.md        # save the report
    python evaluate.py --synthetic                       # pipeline sanity check only

Metrics (all computed on labeled products only):
  * AUC       P(random sold-well product outscores random sold-poorly one); 0.5 = coin flip
  * 95% CI    percentile bootstrap (seeded) -- wide with small n, and that's the point
  * buckets   hit rate per score band (<50, 50-79, 80+)
  * precision at the winner threshold, and lift over the base rate
  * cost      average LLM calls / tokens per product, committee vs baseline
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import history
from config import get_config

MIN_N_FOR_CONCLUSIONS = 20


# --------------------------------------------------------------------------- #
# metrics (pure functions -- unit tested)
# --------------------------------------------------------------------------- #

def auc(scores: Sequence[float], labels: Sequence[int]) -> Optional[float]:
    """Mann-Whitney AUC; ties count 0.5. None if a class is missing."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def _percentile(sorted_vals: List[float], q: float) -> float:
    idx = q * (len(sorted_vals) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def bootstrap_ci(
    stat_fn, n_items: int, iterations: int = 1000, seed: int = 0
) -> Optional[Tuple[float, float]]:
    """95% percentile bootstrap of stat_fn(indices). Resamples that make the
    statistic undefined (e.g. only one class drawn) are skipped."""
    rng = random.Random(seed)
    vals: List[float] = []
    for _ in range(iterations):
        idx = [rng.randrange(n_items) for _ in range(n_items)]
        v = stat_fn(idx)
        if v is not None:
            vals.append(v)
    if len(vals) < iterations * 0.5:
        return None
    vals.sort()
    return _percentile(vals, 0.025), _percentile(vals, 0.975)


def bucket_table(scores: Sequence[float], labels: Sequence[int],
                 edges: Sequence[int] = (0, 50, 80, 101)) -> List[dict]:
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        ys = [y for s, y in zip(scores, labels, strict=True) if lo <= s < hi]
        label = f"{lo}+" if hi >= 101 else f"{lo}-{hi - 1}"
        rows.append({
            "bucket": label, "n": len(ys), "sold_well": sum(ys),
            "hit_rate": (sum(ys) / len(ys)) if ys else None,
        })
    return rows


def threshold_stats(scores: Sequence[float], labels: Sequence[int], thr: int) -> dict:
    flagged = [y for s, y in zip(scores, labels, strict=True) if s >= thr]
    positives = sum(labels)
    base = positives / len(labels) if labels else None
    precision = (sum(flagged) / len(flagged)) if flagged else None
    return {
        "threshold": thr,
        "flagged": len(flagged),
        "hits": sum(flagged),
        "precision": precision,
        "recall": (sum(flagged) / positives) if positives else None,
        "base_rate": base,
        "lift": (precision / base) if precision is not None and base else None,
    }


def summarize(scores: Sequence[float], labels: Sequence[int], thr: int) -> dict:
    n = len(scores)
    point = auc(scores, labels)
    ci = None
    if point is not None and n >= 10:
        ci = bootstrap_ci(lambda idx: auc([scores[i] for i in idx], [labels[i] for i in idx]), n)
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    return {
        "n": n, "positives": len(pos), "negatives": len(neg),
        "auc": point, "auc_ci": ci,
        "mean_score_sold_well": (sum(pos) / len(pos)) if pos else None,
        "mean_score_sold_poorly": (sum(neg) / len(neg)) if neg else None,
        "buckets": bucket_table(scores, labels),
        "at_threshold": threshold_stats(scores, labels, thr),
    }


def paired_auc_diff(a: Sequence[float], b: Sequence[float], labels: Sequence[int]) -> Optional[dict]:
    """AUC(a) - AUC(b) on the same products, with a paired bootstrap CI."""
    da, db = auc(a, labels), auc(b, labels)
    if da is None or db is None:
        return None

    def stat(idx):
        lab = [labels[i] for i in idx]
        x, y = auc([a[i] for i in idx], lab), auc([b[i] for i in idx], lab)
        return None if x is None or y is None else x - y

    ci = bootstrap_ci(stat, len(labels)) if len(labels) >= 10 else None
    return {"diff": da - db, "ci": ci}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #

def to_label(outcome: str) -> int:
    return 1 if outcome == "sold_well" else 0


def avg_usage(rows: List[dict]) -> Optional[dict]:
    usages = []
    for r in rows:
        if r.get("usage_json"):
            try:
                usages.append(json.loads(r["usage_json"]))
            except json.JSONDecodeError:
                pass
    if not usages:
        return None
    n = len(usages)
    reported = any(u.get("tokens_reported") for u in usages)
    return {
        "products": n,
        "avg_calls": sum(u["calls"] for u in usages) / n,
        "avg_tokens": (sum(u["total_tokens"] for u in usages) / n) if reported else None,
        "avg_wall_s": sum((u.get("wall_time_s") or 0) for u in usages) / n,
    }


def run_baseline(rows: List[dict], llm) -> Dict[int, dict]:
    """Run the single-prompt baseline on each labeled row that stored its raw
    input. Returns {row id: {"score": int, "usage": summary}}."""
    from baseline import SinglePromptBaseline
    from metrics import RunMetrics
    from models import RawProductData

    baseline = SinglePromptBaseline(llm)
    out: Dict[int, dict] = {}
    for r in rows:
        if not r.get("raw_json"):
            continue
        meter = RunMetrics()
        try:
            raw = RawProductData.model_validate_json(r["raw_json"])
            verdict = baseline.run(raw, meter=meter)
        except Exception as e:  # keep going; report how many failed
            print(f"  baseline failed for '{r['product_name']}': {e}", file=sys.stderr)
            continue
        out[r["id"]] = {"score": verdict.confidence_score, "usage": meter.summary()}
    return out


def synthetic_rows(n: int = 40, seed: int = 7) -> Tuple[List[dict], Dict[int, dict]]:
    """FAKE data to exercise the code path. The committee gets a weak positive
    signal and the baseline a weaker one by construction -- do not read
    anything into the numbers."""
    rng = random.Random(seed)
    rows, base = [], {}
    for i in range(1, n + 1):
        sold = rng.random() < 0.45
        committee = max(0, min(100, int(rng.gauss(78 if sold else 66, 14))))
        baseline = max(0, min(100, int(rng.gauss(74 if sold else 68, 14))))
        rows.append({
            "id": i, "product_name": f"synthetic-{i}",
            "confidence_score": committee,
            "outcome": "sold_well" if sold else "sold_poorly",
            "usage_json": json.dumps({"calls": 5, "total_tokens": 9000, "tokens_reported": True,
                                      "wall_time_s": 30.0}),
        })
        base[i] = {"score": baseline, "usage": {"calls": 1, "total_tokens": 1800,
                                                 "tokens_reported": True, "wall_time_s": 6.0}}
    return rows, base


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #

def _pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def _num(x: Optional[float], d: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def _auc_cell(s: dict) -> str:
    if s["auc"] is None:
        return "n/a (needs both outcomes)"
    if s["auc_ci"]:
        return f"{s['auc']:.2f} (95% CI {s['auc_ci'][0]:.2f}-{s['auc_ci'][1]:.2f})"
    return f"{s['auc']:.2f} (CI needs n>=10)"


def render_markdown(committee: dict, baseline: Optional[dict], diff: Optional[dict],
                    usage_c: Optional[dict], usage_b: Optional[dict],
                    n_total: int, n_paired: int, synthetic: bool, thr: int,
                    missed: Optional[dict] = None) -> str:
    L: List[str] = ["# Evaluation results", ""]
    if synthetic:
        L += ["> **SYNTHETIC DATA.** Generated only to exercise this script. "
              "These numbers say nothing about the committee.", ""]
    L += [
        f"Labeled products: **{n_total}** "
        f"({committee['positives']} sold well / {committee['negatives']} sold poorly).",
        "",
    ]
    if n_total < MIN_N_FOR_CONCLUSIONS and not synthetic:
        L += [f"> **Too few labels (n={n_total} < {MIN_N_FOR_CONCLUSIONS}) to conclude anything.** "
              "Treat every number below as anecdotal.", ""]

    L += ["## Does the committee score predict sales?", "",
          f"- AUC: **{_auc_cell(committee)}** (0.5 = no better than chance)",
          f"- Mean score, sold well vs sold poorly: "
          f"{_num(committee['mean_score_sold_well'], 1)} vs {_num(committee['mean_score_sold_poorly'], 1)}", "",
          "| Score band | Products | Sold well | Hit rate |", "|---|---|---|---|"]
    for b in committee["buckets"]:
        L.append(f"| {b['bucket']} | {b['n']} | {b['sold_well']} | {_pct(b['hit_rate'])} |")
    t = committee["at_threshold"]
    L += ["", f"At the winner threshold (>= {thr}): flagged {t['flagged']}, hits {t['hits']}, "
              f"precision {_pct(t['precision'])}, base rate {_pct(t['base_rate'])}, "
              f"lift {_num(t['lift'])}x.", ""]

    if baseline:
        L += ["## Ablation: 5-agent committee vs single prompt", "",
              f"Compared on the **{n_paired}** labeled products that stored their raw input "
              "(same products, same data, same model).", "",
              "| System | AUC | Precision @ threshold | Avg LLM calls | Avg tokens |",
              "|---|---|---|---|---|"]
        L.append(f"| Committee | {_auc_cell(committee)} | {_pct(t['precision'])} | "
                 f"{_num(usage_c['avg_calls'], 1) if usage_c else 'n/a'} | "
                 f"{_num(usage_c['avg_tokens'], 0) if usage_c and usage_c['avg_tokens'] else 'n/a'} |")
        bt = baseline["at_threshold"]
        L.append(f"| Single prompt | {_auc_cell(baseline)} | {_pct(bt['precision'])} | "
                 f"{_num(usage_b['avg_calls'], 1) if usage_b else 'n/a'} | "
                 f"{_num(usage_b['avg_tokens'], 0) if usage_b and usage_b['avg_tokens'] else 'n/a'} |")
        L.append("")
        if diff:
            ci = diff["ci"]
            verdict = "inconclusive"
            if ci:
                verdict = ("committee better" if ci[0] > 0 else
                           "single prompt better" if ci[1] < 0 else
                           "inconclusive (CI includes 0)")
            L.append(f"AUC difference (committee - single prompt): **{diff['diff']:+.2f}**"
                     + (f", 95% CI {ci[0]:+.2f} to {ci[1]:+.2f}" if ci else "")
                     + f" -> *{verdict}*.")
            L.append("")
        L.append("If the committee does not clearly beat the single prompt, its extra calls "
                 "are cost without proven benefit -- report that honestly.")
        L.append("")

    if missed and missed.get("eliminated_tested"):
        L += ["## Did the eliminator miss good products?", "",
              f"Of the products it eliminated (pre-screen rules or a committee score below {thr}) "
              f"that you tested anyway, **{missed['eliminated_sold_well']} of "
              f"{missed['eliminated_tested']}** sold well.",
              "Those are its false negatives. A high share means the thresholds are too strict. "
              "Eliminated products are only tested when someone chooses to, so this is a lower bound.", ""]

    L += ["## Caveats", "",
          "- Labels are self-reported sales outcomes from a few test runs, not a controlled experiment.",
          "- Products you chose to test were probably already high-scored (selection bias): "
          "low scorers are rarely tested, which compresses measurable AUC.",
          "- 'Sold well' is subjective unless you define it up front (e.g. >= N orders in 14 days).",
          "- LLM output varies between runs; one run per product is one sample.", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Evaluate committee scores against real outcomes")
    p.add_argument("--db", default=None, help="History database path (default: configured one)")
    p.add_argument("--baseline", action="store_true", help="Also run the single-prompt ablation (costs LLM calls)")
    p.add_argument("--backend", choices=["anthropic", "local", "gemini"], default="anthropic")
    p.add_argument("--model", default=None)
    p.add_argument("--base-url", default=None)
    p.add_argument("--out", default=None, help="Write the Markdown report to this file")
    p.add_argument("--synthetic", action="store_true", help="Use FAKE data to sanity-check the script")
    args = p.parse_args(argv)

    thr = get_config().winner_threshold
    baseline_scores: Dict[int, dict] = {}

    if args.synthetic:
        rows, baseline_scores = synthetic_rows()
    else:
        if args.db:
            history.set_db_path(args.db)
        history.init_db()
        rows = history.list_labeled(committee_only=True)
        if not rows:
            print("No labeled products yet. Mark products 'Sold' / 'Didn't sell' in the dashboard first.")
            return 1
        if args.baseline:
            from llm import make_llm
            print(f"Running single-prompt baseline on {sum(1 for r in rows if r.get('raw_json'))} products...")
            baseline_scores = run_baseline(rows, make_llm(args.backend, args.model, args.base_url))

    labels = [to_label(r["outcome"]) for r in rows]
    scores = [r["confidence_score"] for r in rows]
    committee = summarize(scores, labels, thr)

    baseline = diff = usage_c = usage_b = None
    n_paired = 0
    if baseline_scores:
        paired = [r for r in rows if r["id"] in baseline_scores]
        n_paired = len(paired)
        pl = [to_label(r["outcome"]) for r in paired]
        pc = [r["confidence_score"] for r in paired]
        pb = [baseline_scores[r["id"]]["score"] for r in paired]
        committee_paired = summarize(pc, pl, thr)
        baseline = summarize(pb, pl, thr)
        diff = paired_auc_diff(pc, pb, pl)
        usage_c = avg_usage(paired)
        usage_b = avg_usage([{"usage_json": json.dumps(baseline_scores[r["id"]]["usage"])} for r in paired])
        committee = committee_paired  # fair comparison: same products in both columns

    missed = None if args.synthetic else history.get_calibration_stats()
    report = render_markdown(committee, baseline, diff, usage_c, usage_b,
                             n_total=len(rows), n_paired=n_paired, synthetic=args.synthetic, thr=thr,
                             missed=missed)
    print(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
