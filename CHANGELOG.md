# Changelog

## Unreleased

- **Gemini backend** (`--backend gemini --model <model>`, `GEMINI_API_KEY`) via Google's OpenAI-compatible
  endpoint, with tool_choice "auto", more HTTP retries for rate limits and one product at a time by default.
  Tested against a mock only; not yet against a live key.
- Verified once against the live Gemini API with `gemma-4-26b-a4b-it`. That run found and fixed:
  hosted reasoning models answering in text with `<thought>` blocks before the JSON (now recovered
  instead of retried), the provider's real error text being hidden behind "Error code: 400", and agents
  misreading the supplier cost as a retail price ("fatal margin" red flag). Agents now receive short
  data notes explaining the price fields and the calculator's margin estimate.
- `--workers N` to control how many products are evaluated in parallel.
- Photo analysis is now recognized for more local/hosted vision models (gemma3/4, qwen2.5-vl, Gemini).
- README: what it takes to run the project for free, and a rough ScraperAPI credit budget.
- 108 tests.

## v0.2.0

**From a scorer to a screener.**

- Rule-based **pre-screen** before the LLM (`prescreen.py`): low rating, extreme saturation, many
  complaint hits, collapsing search interest. Only fires on data that exists. `--no-prescreen` disables it.
- **Ranked shortlist** with rank numbers; ties broken by lower brand risk, then more real orders.
  `--top N` keeps the N best.
- Dashboard lists **every eliminated product with its reasons** (pre-screen rule, committee score and
  red flags, or top-N cutoff) and shows the funnel: scanned -> pre-screened out -> evaluated -> shortlisted.
- Eliminated products can be marked "tried it anyway: sold / did not sell"; the dashboard and
  `evaluate.py` then report the eliminator's **false negatives**.
- Fixes found while testing against a real local model (gemma4 on Ollama): score fields now state the
  0-100 scale (models answered 0-10), the Judge no longer has to produce fields the code fills itself,
  and a run where every evaluation fails no longer overwrites the existing dashboard data.
- History database migrates automatically (adds `stage` and `reject_reasons`); existing rows keep working.
- 100 tests.

## v0.1.0

First public release: five-agent committee, real-signal grounding, Claude / OpenAI-compatible
backends, Flask dashboard with outcome tracking, cost and latency metering, evaluation harness
with a single-prompt baseline, keyless demo, tests, CI and Docker files.
