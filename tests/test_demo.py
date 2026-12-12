import json

import history
import main as main_module
from models import CommitteeVerdict


def test_demo_runs_end_to_end_without_keys(demo_env):
    assert main_module.main(["--demo"]) == 0

    data = json.loads((demo_env / "products.json").read_text(encoding="utf-8"))
    assert data["demo"] is True
    assert data["total_scanned"] == 7
    assert data["total_winners"] == 4
    assert all(p["confidence_score"] >= 80 for p in data["products"])
    assert [p["confidence_score"] for p in data["products"]] == sorted(
        (p["confidence_score"] for p in data["products"]), reverse=True
    )
    assert data["run_totals"]["calls"] == 35  # 7 products x 5 agents
    assert all(p["usage"]["calls"] == 5 for p in data["products"])


def test_demo_does_not_touch_the_real_database(demo_env):
    main_module.main(["--demo"])
    assert (demo_env / "demo.db").exists()
    assert history.get_db_path() == demo_env / "demo.db"


def test_second_demo_run_starts_clean(demo_env):
    main_module.main(["--demo"])
    main_module.main(["--demo"])
    assert len(history.list_recent()) == 7  # demo db is recreated, not appended to


def test_recorded_responses_all_validate():
    from pathlib import Path
    root = Path(main_module.__file__).parent / "demo"
    responses = json.loads((root / "responses.json").read_text(encoding="utf-8"))["products"]
    products = json.loads((root / "products.json").read_text(encoding="utf-8"))
    assert {p["product_name"] for p in products} == set(responses)
    for r in responses.values():
        CommitteeVerdict.model_validate(r["verdict"])


def test_dashboard_renders_demo_and_accepts_outcomes(demo_env, monkeypatch):
    import importlib
    import sys
    from pathlib import Path

    main_module.main(["--demo"])
    sys.path.insert(0, str(Path(main_module.__file__).parent / "webapp"))
    webapp = importlib.import_module("app")
    monkeypatch.setattr(webapp, "DATA_PATH", str(demo_env / "products.json"))
    client = webapp.app.test_client()

    page = client.get("/")
    html = page.get_data(as_text=True)
    assert page.status_code == 200
    assert "DEMO MODE" in html and html.count('class="ticket"') == 4 and "calls" in html

    assert client.post("/api/outcome", json={"history_id": 1, "outcome": "bogus"}).status_code == 400
    assert client.post("/api/outcome", json={"history_id": 9999, "outcome": "sold_well"}).status_code == 404
    ok = client.post("/api/outcome", json={"history_id": 1, "outcome": "sold_well"})
    assert ok.status_code == 200 and ok.get_json()["calibration"]["tested_count"] == 1


def test_total_failure_does_not_wipe_existing_dashboard_data(demo_env, monkeypatch):
    """If every evaluation fails (e.g. Ollama is down) the run must say so and
    leave the previous products.json alone instead of overwriting it with nothing."""
    from pathlib import Path

    from conftest import FakeLLM

    class Down(FakeLLM):
        def _send_text(self, system_prompt, content, max_tokens):
            raise ConnectionError("Ollama is not running")

    dashboard = demo_env / "products.json"
    dashboard.write_text('{"sentinel": true}', encoding="utf-8")
    candidates = demo_env / "candidates.json"
    candidates.write_text(
        (Path(main_module.__file__).parent / "demo" / "products.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.setattr(main_module, "make_llm", lambda *a, **k: Down())

    assert main_module.main(["--input", str(candidates), "--backend", "local"]) == 2
    assert dashboard.read_text(encoding="utf-8") == '{"sentinel": true}'
