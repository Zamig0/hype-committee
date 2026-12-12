"""
webapp/app.py
Small Flask server: reads webapp/products.json (produced by main.py) and
renders it as a visual dashboard.

Usage:
    python webapp/app.py
    -> open http://127.0.0.1:5000

Data source:
    Running main.py writes webapp/products.json (only products at or above the
    winner threshold). This server re-reads that file on every request, so
    re-running main.py and refreshing the page is enough.
"""

from __future__ import annotations

import json
import os
import sys

from flask import Flask, jsonify, render_template, request

# history.py lives one folder up -- add it to the path so it can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import history
from config import get_config

app = Flask(__name__)

DATA_PATH = os.path.join(os.path.dirname(__file__), "products.json")


def load_data() -> dict:
    if not os.path.exists(DATA_PATH):
        return {
            "generated_at": None, "total_scanned": 0, "total_winners": 0,
            "calibration": None, "products": [],
        }
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@app.route("/")
def dashboard():
    data = load_data()
    return render_template("index.html", data=data)


@app.route("/api/products")
def api_products():
    """Ham JSON -- ileride kendi frontend'ini yazmak istersen diye."""
    return jsonify(load_data())


@app.route("/api/outcome", methods=["POST"])
def api_outcome():
    """Called when the user marks the real-world result of a product they
    tested -- the entry point of the feedback loop.
    Expected JSON body: {"history_id": int, "outcome": "sold_well"|"sold_poorly"|"untested"}
    """
    # Demo data lives in its own database so it never touches real history.
    history.set_db_path(get_config().demo_db_path if load_data().get("demo") else None)
    payload = request.get_json(silent=True) or {}
    history_id = payload.get("history_id")
    outcome = payload.get("outcome")

    if not history_id or outcome not in ("sold_well", "sold_poorly", "untested"):
        return jsonify({"ok": False, "error": "Invalid history_id or outcome"}), 400

    ok = history.update_outcome(int(history_id), outcome)
    if not ok:
        return jsonify({"ok": False, "error": "Record not found"}), 404

    return jsonify({"ok": True, "calibration": history.get_calibration_stats()})


if __name__ == "__main__":
    # Demo data uses its own database; never create/touch the real one for it.
    history.set_db_path(get_config().demo_db_path if load_data().get("demo") else None)
    history.init_db()
    # Safe defaults: local access only, debug off.
    # Gerekirse: FLASK_DEBUG=1 HOST=0.0.0.0 python webapp/app.py
    app.run(
        debug=os.environ.get("FLASK_DEBUG") == "1",
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
    )
