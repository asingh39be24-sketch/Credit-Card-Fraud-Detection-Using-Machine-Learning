"""
Flask demo for the Credit Card Fraud Detection project.

Run:
    python train_models.py --data creditcard.csv     # once, creates models/fraud_model.joblib
    python app.py                                    # then open http://127.0.0.1:5000

The V1..V28 columns are anonymised PCA components, so nobody can type them by hand.
The page therefore lets you (a) load a real example transaction from the held-out test set,
(b) paste a full CSV row from the dataset, or (c) edit any value and re-predict.
"""
import json
import random
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "models" / "fraud_model.joblib"
SAMPLES_PATH = BASE / "models" / "samples.json"
RESULTS_PATH = BASE / "results" / "results.json"

if not MODEL_PATH.exists():
    raise SystemExit("Model not found. Run:  python train_models.py --data creditcard.csv")

bundle = joblib.load(MODEL_PATH)
PIPELINE = bundle["pipeline"]
THRESHOLD = float(bundle["threshold"])
FEATURES = list(bundle["features"])  # Time, V1..V28, Amount
SAMPLES = json.loads(SAMPLES_PATH.read_text()) if SAMPLES_PATH.exists() else {"genuine": [], "fraud": []}
INFO = {}
if RESULTS_PATH.exists():
    r = json.loads(RESULTS_PATH.read_text())
    INFO = {
        "model": r["best_combination"]["model"],
        "strategy": r["best_combination"]["strategy"],
        "threshold": THRESHOLD,
        "precision": r["test_at_threshold"]["precision"],
        "recall": r["test_at_threshold"]["recall"],
        "pr_auc": r["test_at_threshold"]["pr_auc"],
    }

app = Flask(__name__)


def predict_row(values):
    """values: dict feature -> float. Returns probability and verdict."""
    frame = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    proba = float(PIPELINE.predict_proba(frame)[0, 1])
    return {"probability": proba, "threshold": THRESHOLD, "is_fraud": proba >= THRESHOLD}


@app.route("/")
def index():
    return render_template("index.html", features=FEATURES, info=INFO, threshold=THRESHOLD)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    values, problems = {}, []
    for f in FEATURES:
        raw = payload.get(f)
        try:
            values[f] = float(raw)
        except (TypeError, ValueError):
            problems.append(f)
    if problems:
        return jsonify({"error": "Missing or non-numeric value for: " + ", ".join(problems)}), 400
    return jsonify(predict_row(values))


@app.route("/api/sample/<kind>")
def api_sample(kind):
    if kind not in ("genuine", "fraud") or not SAMPLES.get(kind):
        return jsonify({"error": "unknown sample type"}), 404
    return jsonify(random.choice(SAMPLES[kind]))


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=5000)
