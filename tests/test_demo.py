import json

import history
import main as main_module
from models import CommitteeVerdict


def test_demo_runs_end_to_end_without_keys(demo_env):
    assert main_module.main(["--demo"]) == 0

    data = json.loads((demo_env / "products.json").read_text(encoding="utf-8"))
    assert data["demo"] is True
    assert data["total_scanned"] == 9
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
    assert len(history.list_recent()) == 9  # demo db is recreated, not appended to


def test_recorded_responses_all_validate():
    from pathlib import Path
    root = Path(main_module.__file__).parent / "demo"
    responses = json.loads((root / "responses.json").read_text(encoding="utf-8"))["products"]
    products = json.loads((root / "products.json").read_text(encoding="utf-8"))
    # every committee-evaluated product has recorded answers; pre-screened ones do not need any
    assert set(responses) <= {p["product_name"] for p in products}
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


def test_demo_shows_the_funnel_and_why_each_product_was_eliminated(demo_env):
    main_module.main(["--demo"])
    data = json.loads((demo_env / "products.json").read_text(encoding="utf-8"))

    assert data["funnel"] == {
        "scanned": 9, "prescreened_out": 2, "evaluated": 7, "shortlisted": 4,
        "eliminated_by_committee": 3, "outside_top_n": 0,
    }
    assert [p["rank"] for p in data["products"]] == [1, 2, 3, 4]
    stages = sorted(e["stage"] for e in data["eliminated"])
    assert stages == ["committee", "committee", "committee", "prescreen", "prescreen"]
    assert all(e["reasons"] for e in data["eliminated"])
    pre = {e["product_name"]: e for e in data["eliminated"] if e["stage"] == "prescreen"}
    assert any("3.3" in r for r in pre["Glow-in-the-Dark Phone Case Sticker Pack"]["reasons"])
    assert len(pre["Mini Desktop Fan USB Rechargeable"]["reasons"]) == 2


def test_top_option_trims_the_shortlist_and_keeps_the_rest_listed(demo_env):
    main_module.main(["--demo", "--top", "2"])
    data = json.loads((demo_env / "products.json").read_text(encoding="utf-8"))
    assert len(data["products"]) == 2 and data["top_n"] == 2
    assert sorted(e["stage"] for e in data["eliminated"]).count("cutoff") == 2


def test_no_prescreen_flag_sends_everything_to_the_committee(demo_env):
    main_module.main(["--demo", "--no-prescreen"])
    data = json.loads((demo_env / "products.json").read_text(encoding="utf-8"))
    assert data["funnel"]["prescreened_out"] == 0


def test_eliminated_cards_render_and_accept_outcomes(demo_env, monkeypatch):
    import importlib
    import sys
    from pathlib import Path

    main_module.main(["--demo"])
    sys.path.insert(0, str(Path(main_module.__file__).parent / "webapp"))
    webapp = importlib.import_module("app")
    monkeypatch.setattr(webapp, "DATA_PATH", str(demo_env / "products.json"))
    client = webapp.app.test_client()

    html = client.get("/").get_data(as_text=True)
    assert html.count('class="elim"') == 5 and "Tried it anyway?" in html
    assert "pre-screened out" in html and "#1 " in html

    # mark a pre-screened product as "sold well": the miss shows up in the stats
    data = json.loads((demo_env / "products.json").read_text(encoding="utf-8"))
    pre = next(e for e in data["eliminated"] if e["stage"] == "prescreen")
    res = client.post("/api/outcome", json={"history_id": pre["history_id"], "outcome": "sold_well"})
    cal = res.get_json()["calibration"]
    assert (cal["eliminated_tested"], cal["eliminated_sold_well"]) == (1, 1)


def test_rerun_does_not_duplicate_history_rows(demo_env, monkeypatch):
    """Second run within the dedup window: committee verdicts come from the cache
    and pre-screen rejections reuse their stored row."""
    from pathlib import Path

    from conftest import FakeLLM, make_raw

    good, junk = make_raw("Good Lamp"), make_raw("Junk Lamp", similar_listings_count=5000)
    candidates = demo_env / "candidates.json"
    candidates.write_text(json.dumps([good.model_dump(mode="json"), junk.model_dump(mode="json")]),
                          encoding="utf-8")
    monkeypatch.setattr(main_module, "make_llm", lambda *a, **k: FakeLLM())
    assert Path(candidates).exists()

    args = ["--input", str(candidates), "--backend", "local"]
    assert main_module.main(args) == 0
    first = history.list_recent()
    assert sorted(r["stage"] for r in first) == ["committee", "prescreen"]

    assert main_module.main(args) == 0
    assert len(history.list_recent()) == 2


def test_gemini_backend_defaults_to_one_worker_and_reports_missing_key(demo_env, monkeypatch, capsys):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert main_module.main(["--backend", "gemini", "--model", "m", "--input", "x.json"]) == 1
    assert "GEMINI_API_KEY" in capsys.readouterr().out

    from conftest import FakeLLM, make_raw
    seen = {}

    def fake_batch(self, products, max_workers=None):
        seen["workers"] = max_workers
        return []

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(main_module, "make_llm", lambda *a, **k: FakeLLM())
    monkeypatch.setattr(main_module.HypeDropshippingCommittee, "evaluate_batch", fake_batch)
    cand = demo_env / "c.json"
    cand.write_text(json.dumps([make_raw("A").model_dump(mode="json")]), encoding="utf-8")
    main_module.main(["--backend", "gemini", "--model", "m", "--input", str(cand)])
    assert seen["workers"] == 1
    main_module.main(["--backend", "gemini", "--model", "m", "--input", str(cand), "--workers", "3"])
    assert seen["workers"] == 3
