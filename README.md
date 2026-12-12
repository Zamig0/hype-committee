# Hype Dropshipping Committee

[![CI](https://github.com/Zamig0/hype-committee/actions/workflows/ci.yml/badge.svg)](https://github.com/Zamig0/hype-committee/actions/workflows/ci.yml)

A multi-agent LLM pipeline that scouts dropshipping products and scores them for
**AI-generated-content marketing** (AI personas showing the product in TikTok / Reels-style
videos). Winners (score ≥ 80) appear on a local dashboard with reasoning, risk flags, a margin
estimate, per-product LLM cost/latency and ready-to-use video prompts.

What makes it more than a prompt chain: it grounds agents in **real signals** (order counts,
Google Trends, Meta Ad Library, saturation, complaint scans), keeps arithmetic out of the LLM,
records **real sales outcomes** to measure itself, and ships an **evaluation harness** that
compares the 5-agent committee against a single-prompt baseline.

![Dashboard (demo data)](docs/dashboard.png)

> Screenshot uses the bundled **synthetic demo data**, not real market data.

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
    C --> D[Trend Hunter: factual brief]
    D --> E[Hype Forecaster<br/>the advocate]
    D --> F[Realist / Skeptic<br/>the devil's advocate]
    C --> G[AI-Content Matchmaker<br/>can AI render it?]
    E --> H[Judge: final verdict 0-100]
    F --> H
    G --> H
    H --> I[(SQLite history<br/>dedup, outcomes, usage)]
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
winner threshold, a paired AUC difference vs the baseline, and average calls/tokens per product.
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

## Real usage

```bash
cp .env.example .env     # then export the variables you need
```

| Variable | Needed for |
|---|---|
| `ANTHROPIC_API_KEY` | Claude backend |
| `SCRAPER_API_KEY` | AliExpress scan ([ScraperAPI](https://www.scraperapi.com/)) |
| `META_ACCESS_TOKEN` | Meta Ad Library signal (optional, skipped if unset) |

```bash
# Claude
python main.py --input candidates.json

# Local model (Ollama example); optional vision model for real image analysis
ollama pull llama3.1 && ollama pull llama3.2-vision
python main.py --backend local --model llama3.1 --vision-model llama3.2-vision --input candidates.json

# AliExpress scan (needs SCRAPER_API_KEY); faster/cheaper variant:
python main.py --backend local --model llama3.1 --skip-trends --skip-meta-ads --max-detail-fetches 10
```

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

Tests cover the margin calculator, model coercion (`_flatten_to_str`), the history DB
(dedup, calibration, schema migration), LLM retry/metering, the full orchestrator with a mock LLM,
the evaluation metrics, and the demo end to end including the dashboard. CI runs lint, tests and the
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
margin.py          deterministic margin estimator
meta_ads.py        Meta Ad Library check (optional)
history.py         SQLite: dedup, outcomes, usage, eval data
dashboard.py       builds the dashboard JSON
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

## License

MIT, see [LICENSE](LICENSE).
