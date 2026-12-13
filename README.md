# Hype Dropshipping Committee

[![CI](https://github.com/Zamig0/hype-committee/actions/workflows/ci.yml/badge.svg)](https://github.com/Zamig0/hype-committee/actions/workflows/ci.yml)

A multi-agent LLM pipeline that **screens dropshipping candidates down to a ranked shortlist**
for AI-generated-content marketing (AI personas showing the product in TikTok / Reels-style
videos). Instead of opening 100 listings one by one, you get the best few with the evidence
behind each (reasoning, risk flags, margin estimate, per-product LLM cost) -- **and every
eliminated product with the reason it was dropped**, so nothing is rejected silently.

What makes it more than a prompt chain: it grounds agents in **real signals** (order counts,
Google Trends, Meta Ad Library, saturation, complaint scans), keeps arithmetic out of the LLM,
records **real sales outcomes** to measure itself, and ships an **evaluation harness** that
compares the 5-agent committee against a single-prompt baseline.

![Ranked shortlist (demo data)](docs/dashboard.png)

![Eliminated products with reasons (demo data)](docs/eliminated.png)

> Screenshots use the bundled **synthetic demo data**, not real market data.

## Try it in two minutes (no API keys, no network)

```bash
git clone https://github.com/Zamig0/hype-committee.git
cd hype-committee
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py --demo
python webapp/app.py                                   # http://127.0.0.1:5000
```

Or with Docker: `docker compose up demo`

The demo replays hand-written sample answers through the **real** pipeline (prompt building,
schema validation, Judge overrides, history DB, dashboard). Only the model call is replaced.
Demo data lives in its own database and never touches your real history.

## How it works

```mermaid
flowchart TD
    A[AliExpress listings or candidates.json] --> B[Gatekeeper: cheap YES/NO LLM filter]
    B --> C[Real signals: orders, reviews, Google Trends,<br/>saturation, complaint scan, Meta Ad Library, margin]
    C --> P{Pre-screen: hard rules<br/>no LLM}
    P -- fails a rule --> X[Eliminated list<br/>with reasons]
    P -- passes --> D[Trend Hunter: factual brief]
    D --> E[Hype Forecaster<br/>the advocate]
    D --> F[Realist / Skeptic<br/>the devil's advocate]
    C --> G[AI-Content Matchmaker<br/>can AI render it?]
    E --> H[Judge: final verdict 0-100]
    F --> H
    G --> H
    H -- score below threshold or outside top N --> X
    H -- ranked --> S[Shortlist]
    S --> I[(SQLite history<br/>dedup, outcomes, usage)]
    X --> I
    I --> J[Flask dashboard]
    J -- sold / did not sell --> I
    I --> K[evaluate.py<br/>AUC, score bands, ablation]
```

Design principles:

- **No invented data.** Missing signals stay empty and agents are told "no data".
- **Arithmetic is not delegated to the LLM.** `margin.py` is plain Python.
- **Backend-agnostic.** Claude API or any OpenAI-compatible local server (Ollama, llama.cpp, vLLM, LM Studio).
- **Resilient to small local models.** Schema validation with automatic retry-with-correction; nested objects in string fields are flattened instead of crashing the run.
- **Measurable.** Outcomes you record feed a calibration stat and the evaluation harness.

## From 100 candidates to a shortlist

1. **Pre-screen (no LLM).** Cheap rules on real scraped numbers drop obvious non-starters:
   rating below 3.8 (with at least 30 reviews), 1000+ similar listings, 15+ complaint hits,
   search interest down 25% or more in a week. A rule only fires when its data exists;
   a missing signal is never held against a product. Thresholds live in `config.py`
   (`--no-prescreen` turns the step off).
2. **Committee.** Survivors go through the five agents and get a 0-100 score.
3. **Ranking.** Products at or above the threshold are ranked by score; ties are broken by lower
   brand risk, then more real orders. `--top N` keeps only the N best.
4. **Nothing is hidden.** Every eliminated product appears in the dashboard with its reasons
   (which rule, which score, which red flags). If you try one anyway, mark how it went:
   the dashboard then reports **how many eliminated products turned out to sell** -- the
   eliminator's false negatives -- and `evaluate.py` includes them in its report.

```bash
python main.py --input candidates.json --top 10     # ranked top 10
python main.py --demo                               # see the funnel without any keys
```

What this does and does not claim: it saves the time of gathering signals and reading obvious
non-starters. It does **not** claim the shortlisted products will sell -- that is exactly what
the evaluation harness below is for. The pre-screen runs after the scraper has fetched the detail
data, so it saves LLM time, not ScraperAPI credits.

## Cost & latency tracking

Every LLM attempt (including schema-retry attempts) is metered per product: calls, input/output
tokens, latency, per agent. The dashboard shows it on each card and a total in the header.

- Token counts come from the provider's usage field; if a local server doesn't report them,
  the UI shows calls and time only.
- A dollar estimate appears only if you set `HYPE_PRICE_IN_PER_MTOK` / `HYPE_PRICE_OUT_PER_MTOK`
  (prices change, so none are hard-coded).
- Cached (deduplicated) products show "from cache" and cost nothing.

## Evaluation: does the committee actually work?

`evaluate.py` compares committee scores with **real outcomes** you record in the dashboard
(sold well / sold poorly) and, optionally, with a **single-prompt baseline** on the same products.

```bash
python evaluate.py                                    # committee vs reality
python evaluate.py --baseline --backend local --model llama3.1   # + ablation (runs LLM calls)
python evaluate.py --out docs/EVAL_RESULTS.md         # save the report
```

Reported: AUC with a seeded bootstrap 95% CI, hit rate per score band, precision and lift at the
winner threshold, a paired AUC difference vs the baseline, average calls/tokens per product, and
-- if you tried any eliminated products -- how many of those sold well (the eliminator's misses).
With fewer than 20 labels it says so and refuses to draw conclusions.

**Results: not measured yet.** This repo ships the harness, not a verdict.

| System | Labeled products | AUC (95% CI) | Precision @ 80 | Avg LLM calls |
|---|---|---|---|---|
| 5-agent committee | – | – | – | 5 |
| Single prompt | – | – | – | 1 |

This table gets filled with real numbers once enough products have been tested and labeled.
`python evaluate.py --synthetic` runs the script on **fake** data purely to check the code path.

Known limits of the method: labels are a handful of self-run tests, high scorers are tested far
more often than low scorers (selection bias), and "sold well" needs a definition you fix in advance.
Scores also vary between runs of the same product (a few points in both directions with a local
model), which is why ties are broken by evidence and why sorting beats a hard cutoff near 80.

## Real usage

```bash
cp .env.example .env     # then export the variables you need
```

| Variable | Needed for |
|---|---|
| `ANTHROPIC_API_KEY` | Claude backend |
| `GEMINI_API_KEY` | Google Gemini backend (has a free, rate-limited tier) |
| `SCRAPER_API_KEY` | AliExpress scan ([ScraperAPI](https://www.scraperapi.com/), has a free plan) |
| `META_ACCESS_TOKEN` | Meta Ad Library signal (optional, skipped if unset) |

```bash
# Claude
python main.py --input candidates.json

# Local model (Ollama example); optional vision model for real image analysis
ollama pull llama3.1 && ollama pull llama3.2-vision
python main.py --backend local --model llama3.1 --vision-model llama3.2-vision --input candidates.json

# Google Gemini (free tier available). Pick a current Flash model from Google's model list.
set GEMINI_API_KEY=your_key        # macOS/Linux: export GEMINI_API_KEY=your_key
python main.py --backend gemini --model <gemini-flash-model> --input candidates.json
# Gemma 4 is also hosted on the Gemini API (e.g. --model gemma-4-26b-a4b-it); see Google's "Run Gemma with the Gemini API" page for the current names

# AliExpress scan (needs SCRAPER_API_KEY); faster/cheaper variant:
python main.py --backend local --model llama3.1 --skip-trends --skip-meta-ads --max-detail-fetches 10
```

### Running it for free (or close to it)

| Piece | Free option | Catch |
|---|---|---|
| LLM | **Ollama** (local models) | Runs on your machine; about 3 minutes per product with a mid-size model, because Ollama handles requests one at a time |
| LLM | **Gemini API free tier** | Rate-limited per minute and per day (limits vary by model, see Google AI Studio), so the run defaults to one product at a time (`--workers`). On the free tier Google may use prompts to improve its products; listing data is public, but don't send anything private. Tried twice against the live API with `gemma-4-26b-a4b-it` (the same product both times, 1.5 to 3 minutes per product including Google-side 503 retries); Gemini Flash models have not been tried |
| Scraping | **ScraperAPI free plan** (1,000 credits per month, 5 concurrent connections) | JavaScript-rendered requests cost more than one credit each, and this scraper renders every page. Check your real cost per request in the ScraperAPI dashboard |
| No scraping at all | `--input candidates.json` or `--demo` | You supply the candidates |

Rough ScraperAPI budgeting: a scan makes one request per category page (10 by default) plus two per
detail-checked product (page and saturation search). The default settings are about 60 requests, which
at 10 credits each would be most of a month's free credits in one go. A small scan
(`--max-per-category 3 --max-detail-fetches 3`) is about 16 requests, so a handful of runs fit in the free plan.
The per-request credit cost is an assumption here; verify it with ScraperAPI's cost estimator before relying on it.

`candidates.json` is a list of objects matching `RawProductData` in `models.py`
(see `demo/products.json` for an example).

Docker for real data: `docker compose --profile real up dashboard` and
`docker compose --profile real run --rm scan --backend local --model llama3.1`.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

Tests cover the margin calculator, model coercion (`_flatten_to_str`), the pre-screen rules,
shortlist ranking and the eliminated list, the history DB (dedup, calibration, schema migration),
LLM retry/metering, the full orchestrator with a mock LLM, the evaluation metrics, and the demo end
to end including the dashboard. CI runs lint, tests and the
demo on Python 3.10–3.12.

## Project layout

```
main.py            CLI entry point (--demo, --input, AliExpress scan)
config.py          settings + HYPE_* env overrides
llm.py             Claude / OpenAI-compatible clients, schema retry, usage metering
prompts/           system prompts as Markdown (one file per agent + baseline)
agents/            one module per agent
orchestrator.py    runs the committee (middle three agents concurrently)
models.py          Pydantic schemas
data_sources.py    JSON source + AliExpress scraper
prescreen.py       rule-based elimination before the LLM (thresholds in config.py)
margin.py          deterministic margin estimator
meta_ads.py        Meta Ad Library check (optional)
history.py         SQLite: dedup, outcomes, usage, eval data
dashboard.py       builds the dashboard JSON (ranked shortlist + eliminated list + funnel)
baseline.py        single-prompt control for the ablation
evaluate.py        outcome metrics + ablation report
replay.py, demo/   keyless demo (synthetic data)
webapp/            Flask dashboard
tests/             pytest suite
docs/              screenshot, refactor notes
```

## Limitations & responsible use

- **Scraping is fragile and may violate Terms of Service.** The AliExpress scraper depends on markup
  that changes without notice, and automated access may conflict with AliExpress's ToS. Use it for
  personal research and prefer official APIs or licensed data for anything beyond that.
  `pytrends` is an unofficial library.
- **Scores are model judgments, not sales guarantees.** The margin figure is a rule-of-thumb
  calculator, not scraped competitor pricing. Validate every product before spending on ads or stock.
- Small local models can produce malformed structured output; the code retries, but quality varies by model.
- The pre-screen thresholds are sensible defaults, not tuned values. If it eliminates products you
  would have kept, loosen them in `config.py` (the eliminated list exists so you can notice that).

## License

MIT, see [LICENSE](LICENSE).
