# Demo data

`products.json` and `responses.json` are **synthetic**: hand-written sample products and
hand-written "model answers" used by `python main.py --demo`.

- They are NOT real market data and NOT real LLM output.
- The demo runs through the real pipeline (prompt building, schema validation, Judge
  overrides, history DB, dashboard); only the model call is replaced by `replay.py`.
- Token counts are therefore 0 and latency ~0 in demo mode -- cost tracking shows real
  numbers on real runs.
