# Refactor notes (what moved, what changed)

## Layout
| Before | After |
|---|---|
| `agents.py` (prompts + LLM clients + 5 agents) | `llm.py` (clients), `prompts/*.md`, `agents/` package (one file per agent) |
| constants spread across files | `config.py` (+ `HYPE_*` env overrides) |
| everything in `main.py` | `main.py` (CLI) + `dashboard.py` (JSON payload) |

`from agents import LLMClient, OpenAICompatibleLLMClient` still works (re-exported).

## API changes
- LLM calls take optional `meter=` / `label=` keyword args; agents' `run()` take an optional `meter`.
- New `LLMClient.text_call()` replaces code that reached into `llm._client_instance()`
  (TrendHunter and the AliExpress gatekeeper).
- `CommitteeRunResult` gained `metrics`, `raw`, `from_cache` (all optional).
- `history.DB_PATH` is gone: use `history.set_db_path()` / `HYPE_DB_PATH`.
- `history.save_evaluation()` accepts `raw_json` and `usage_json`; old databases are migrated
  automatically (`ALTER TABLE ... ADD COLUMN`), existing rows keep working.
- The 80 threshold and 7-day dedup window now come from `config.py`.

## Behavior notes
- Prompts are byte-identical to the originals (verified when they were extracted).
- A malformed tool-call JSON from a local model now goes through the schema-retry path instead of
  raising straight out.
- `python main.py` with no flags scans AliExpress (needs `SCRAPER_API_KEY`); the old unused
  `SAMPLE_PRODUCT` was removed in favor of `--demo`.
- Flask binds to 127.0.0.1 with debug off unless `HOST` / `FLASK_DEBUG` are set.
