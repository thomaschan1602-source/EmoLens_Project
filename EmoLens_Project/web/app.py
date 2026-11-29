"""
EmoLens — CBS4702 Final Project
Section 6: Interactive Web Application (Flask backend)

Loads the saved sklearn model artifacts (models/*.joblib) and serves:
  - GET  /              -> the EmoLens single-file UI (index.html)
  - POST /api/predict   -> {text, model?}            -> {label,id,confidence,scores,model}
  - POST /api/predict_batch -> {texts:[...], model?} -> {results:[...]}
  - GET  /api/models    -> list of available models + metrics
  - GET  /api/metrics   -> full metrics.json
  - GET  /api/examples  -> example predictions (incl. incorrect)
  - GET  /api/errors    -> error-analysis cases
  - GET  /api/figures/<name> -> data-exploration / confusion figures

Run:  python app.py    then open http://127.0.0.1:5000
"""
import os, json, time
import numpy as np
import joblib
from flask import Flask, request, jsonify, send_from_directory, abort

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
FIGS_DIR   = os.path.join(ROOT, "figures")

LABELS = ["sadness","joy","love","anger","fear","surprise"]

# ---- load all model artifacts once at startup ----
MODEL_FILES = {
    "baseline-bow": "bow_lr.joblib",
    "baseline-nb":  "tfidf_nb.joblib",
    "improved":     "imp_ngram_cw.joblib",
    "improved-tuned":"imp_chi2_tuned.joblib",
}
MODELS = {}
for key, fn in MODEL_FILES.items():
    p = os.path.join(MODELS_DIR, fn)
    if os.path.exists(p):
        MODELS[key] = joblib.load(p)
print(f"[EmoLens] loaded {len(MODELS)} models: {list(MODELS.keys())}")

# load metrics + examples + errors
with open(os.path.join(MODELS_DIR, "metrics.json")) as f: METRICS = json.load(f)
with open(os.path.join(MODELS_DIR, "example_predictions.json")) as f: EXAMPLES = json.load(f)
try:
    with open(os.path.join(MODELS_DIR, "error_analysis.json")) as f: ERRORS = json.load(f)
except FileNotFoundError: ERRORS = None

DEFAULT_MODEL = METRICS.get("__best__", "imp_chi2_tuned")
# map internal best-name to API key
BEST_KEY = {"imp_chi2_tuned":"improved-tuned","imp_ngram_cw":"improved",
            "bow_lr":"baseline-bow","tfidf_nb":"baseline-nb"}.get(DEFAULT_MODEL, "improved-tuned")

app = Flask(__name__, static_folder=None)

def softmax(x):
    x = np.asarray(x, dtype=float)
    if x.size == 0: return np.array([])
    mx = x.max()
    e = np.exp((x - mx) * 1.5)
    return e / e.sum()

def predict_one(text, model_key):
    model = MODELS[model_key]
    # decision_function or predict_proba
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([text])[0]
        # align classes_ to LABELS order
        classes = list(model.classes_)
        scores = {LABELS[c]: float(proba[i]) for i, c in enumerate(classes)}
        idx = int(np.argmax(proba))
        label = LABELS[classes[idx]]
        confidence = round(float(proba[idx]) * 100, 1)
    else:
        # fallback (NB has predict_proba too, but keep robust)
        pred = int(model.predict([text])[0])
        scores = {l: 0.0 for l in LABELS}; scores[LABELS[pred]] = 1.0
        label = LABELS[pred]; confidence = 100.0
    # fill any missing label
    for l in LABELS:
        scores.setdefault(l, 0.0)
    return {"label": label, "id": LABELS.index(label),
            "confidence": confidence, "scores": scores, "model": model_key}

# ---------------- routes ----------------
@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(force=True, silent=True) or {}
    text = (data.get("text") or "").strip()
    model_key = data.get("model") or BEST_KEY
    if not text:
        return jsonify({"error": "empty input",
                        "message": "Please provide non-empty text."}), 400
    if model_key not in MODELS:
        return jsonify({"error": "unknown model",
                        "message": f"Model '{model_key}' not found. Available: {list(MODELS.keys())}"}), 400
    t0 = time.time()
    res = predict_one(text, model_key)
    res["latency_ms"] = round((time.time() - t0) * 1000, 1)
    return jsonify(res)

@app.route("/api/predict_batch", methods=["POST"])
def api_predict_batch():
    data = request.get_json(force=True, silent=True) or {}
    texts = data.get("texts") or []
    model_key = data.get("model") or BEST_KEY
    if not isinstance(texts, list) or not texts:
        return jsonify({"error": "empty input", "message": "Provide a non-empty 'texts' array."}), 400
    if model_key not in MODELS:
        return jsonify({"error": "unknown model", "message": f"Model '{model_key}' not found."}), 400
    results = [predict_one(t, model_key) for t in texts]
    return jsonify({"model": model_key, "count": len(results), "results": results})

@app.route("/api/models")
def api_models():
    out = []
    for key in MODELS:
        m = METRICS.get({"baseline-bow":"bow_lr","baseline-nb":"tfidf_nb",
                         "improved":"imp_ngram_cw","improved-tuned":"imp_chi2_tuned"}[key], {})
        out.append({"key": key, "name": m.get("name", key),
                    "accuracy": m.get("accuracy"), "macro_f1": m.get("macro_f1"),
                    "type": "baseline" if key.startswith("baseline") else "improved"})
    return jsonify({"models": out, "default": BEST_KEY, "best": BEST_KEY})

@app.route("/api/metrics")
def api_metrics():
    return jsonify(METRICS)

@app.route("/api/examples")
def api_examples():
    return jsonify(EXAMPLES)

@app.route("/api/errors")
def api_errors():
    return jsonify(ERRORS or {})

@app.route("/api/figures/<name>")
def api_figures(name):
    if not name.endswith(".png"): name += ".png"
    p = os.path.join(FIGS_DIR, name)
    if not os.path.exists(p): abort(404)
    return send_from_directory(FIGS_DIR, name)

if __name__ == "__main__":
    print(f"[EmoLens] default model = {BEST_KEY} (best on test)")
    print("[EmoLens] starting http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
