"""
EmoLens — Emotion Classification of Short English Texts (CBS4702 Final Project)
Streamlit front-end: serves the four saved scikit-learn pipelines and renders
the project's real metrics / error analysis / figures.

Run locally:   streamlit run app.py            → http://localhost:8501
Deploy free:   https://share.streamlit.io      (main file path: app.py)
"""

from pathlib import Path

import joblib
import json
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------- constants
ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "figures"
DATA_DIR = ROOT / "data"

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
EMOTION_COLORS = {
    "sadness": "#4A6FA5", "joy": "#D99A26", "love": "#D96A8B",
    "anger": "#C0504D", "fear": "#7C6BAE", "surprise": "#45A99C",
}
MODEL_INFO = {  # key -> (friendly name, family tag)
    "bow_lr": ("BoW + Logistic Regression", "Baseline 1"),
    "tfidf_nb": ("TF-IDF + Naive Bayes", "Baseline 2"),
    "imp_ngram_cw": ("TF-IDF (1–2 g) + Class-Weighted LogReg", "Improved 1"),
    "imp_chi2_tuned": ("TF-IDF (1–3 g) + χ² + Tuned LogReg", "Improved 2 · BEST"),
}
PAGES = ["🏠 Home", "🔎 Sentence Analyzer", "📄 Batch Analyzer",
         "🧪 Test-Set Explorer", "📊 Model Insights", "ℹ️ About & Deploy"]

# ------------------------------------------------------------------- loaders
@st.cache_resource(show_spinner="Loading scikit-learn pipelines…")
def load_models():
    return {key: joblib.load(MODELS_DIR / f"{key}.joblib") for key in MODEL_INFO}

@st.cache_resource(show_spinner="Loading project artifacts…")
def load_json(name):
    with open(MODELS_DIR / name) as f:
        return json.load(f)

@st.cache_data(show_spinner="Loading test split…")
def load_test_data():
    return pd.read_parquet(DATA_DIR / "test.parquet")

# ------------------------------------------------------------------- helpers
def chip(label: str) -> str:
    color = EMOTION_COLORS.get(label, "#5B6B7C")
    return (f"<span style='background:{color};color:#fff;padding:2px 10px;"
            f"border-radius:999px;font-size:0.85em;font-weight:600'>{label}</span>")

def predict_one(pipe, text: str):
    """Return (predicted_label, confidence, {label: prob}) aligned via classes_."""
    clf = pipe.named_steps["clf"]
    probs_raw = pipe.predict_proba([text])[0]
    probs = {LABELS[int(c)]: float(p) for c, p in zip(clf.classes_, probs_raw)}
    label = max(probs, key=probs.get)
    return label, probs[label], probs

def predict_many(pipe, texts):
    clf = pipe.named_steps["clf"]
    P = pipe.predict_proba(texts)
    idx = {int(c): LABELS[int(c)] for c in clf.classes_}
    order = [idx[int(c)] for c in clf.classes_]
    rows = []
    for p in P:
        probs = dict(zip(order, map(float, p)))
        label = max(probs, key=probs.get)
        rows.append((label, probs[label], probs))
    return rows

def conclusion(label: str, conf: float, runner_up: str | None, runner_p: float) -> str:
    if conf >= 0.80:
        band = "The model is **very confident**"
    elif conf >= 0.60:
        band = "The model is **fairly confident**"
    else:
        band = "The model is **uncertain** — this text may be ambiguous or mixed"
    extra = (f" Its closest runner-up is {runner_up} ({runner_p:.1%})."
             if runner_up and runner_p >= 0.15 else "")
    return f"{band} that this text expresses **{label}** ({conf:.1%}).{extra}"

def metric_row(pairs):
    cols = st.columns(len(pairs))
    for col, pair in zip(cols, pairs):
        label, value = pair[0], pair[1]
        col.metric(label, value, help=pair[2] if len(pair) > 2 else None)

# --------------------------------------------------------------- page: home
def page_home():
    st.markdown("# 🔎 EmoLens")
    st.markdown("**Emotion classification of short English texts** — "
                "CBS4702 Final Project · Group Excel Sharing")
    st.markdown(
        "This app serves the four scikit-learn models trained on the "
        "`dair-ai/emotion` dataset (20,000 labelled texts) and lets you explore "
        "their test-set results, per-class behaviour and documented errors.")
    st.markdown(" ".join(chip(l) for l in LABELS), unsafe_allow_html=True)
    st.write("")
    metrics = load_json("metrics.json")
    best = metrics["__best__"]
    metric_row([
        ("Texts", "20,000", "16,000 train · 2,000 validation · 2,000 test"),
        ("Emotions", "6", "sadness · joy · love · anger · fear · surprise"),
        ("Best accuracy", f"{metrics[best]['accuracy']:.3f}", metrics[best]["name"]),
        ("Best macro-F1", f"{metrics[best]['macro_f1']:.3f}", "headline metric under class imbalance"),
    ])
    st.divider()
    st.markdown("#### Where to start")
    st.markdown(
        "- **🔎 Sentence Analyzer** — type any sentence and watch all six emotion scores update\n"
        "- **📄 Batch Analyzer** — classify many lines at once, download a CSV\n"
        "- **🧪 Test-Set Explorer** — sample the real test split and compare the "
        "model's predictions with the gold labels\n"
        "- **📊 Model Insights** — model comparison, per-class F1, confusion "
        "matrix, the 60-error taxonomy and the 14 documented cases")
    st.code("streamlit run app.py", language="bash")
    st.caption("Flask version with games & music lives in web/ — see the About & Deploy page.")

# ------------------------------------------------------ page: sentence analyzer
def page_sentence():
    st.header("🔎 Sentence Analyzer")
    st.caption("Live prediction with the selected model — try your own sentence.")
    text = st.text_area("Your text", key="sentence", height=110,
                        placeholder="e.g. i didn't feel humiliated, i felt relieved…")
    if st.button("Predict emotion", type="primary", key="go"):
        if not text.strip():
            st.warning("Please enter some text first — empty input is not classified.")
        else:
            pipe = load_models()[st.session_state["model"]]
            label, conf, probs = predict_one(pipe, text)
            ranked = sorted(probs.items(), key=lambda kv: -kv[1])
            st.markdown(
                f"Prediction: {chip(label)} &nbsp;·&nbsp; model: "
                f"**{MODEL_INFO[st.session_state['model']][0]}**", unsafe_allow_html=True)
            metric_row([(f"{l} score", f"{p:.1%}") for l, p in ranked[:3]])
            st.write("")
            for l, p in ranked:
                st.progress(min(p, 1.0), text=f"{l}  —  {p:.1%}")
            runner_label, runner_p = (ranked[1][0], ranked[1][1]) if len(ranked) > 1 else (None, 0.0)
            st.info(conclusion(label, conf, runner_label, runner_p))

# -------------------------------------------------------- page: batch analyzer
def page_batch():
    st.header("📄 Batch Analyzer")
    st.caption("One text per line (first 100 lines are classified).")
    raw = st.text_area("Lines to classify", key="batch_text", height=170,
                       placeholder="i feel amazing today\nthis is the worst day ever\n…")
    if st.button("Classify batch", type="primary", key="run_batch"):
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()][:100]
        if not lines:
            st.warning("Please paste at least one non-empty line.")
            return
        pipe = load_models()[st.session_state["model"]]
        rows = predict_many(pipe, lines)
        out = pd.DataFrame({
            "text": lines,
            "predicted": [r[0] for r in rows],
            "confidence": [round(r[1], 4) for r in rows],
        })
        st.dataframe(out, width="stretch", hide_index=True)
        top = out["predicted"].value_counts().index[0]
        st.success(f"Classified {len(out)} lines — most frequent emotion: **{top}**. "
                   "Download the table below.")
        st.download_button("Download CSV", out.to_csv(index=False).encode(),
                           "emolens_batch_predictions.csv", "text/csv", key="dl")

# ------------------------------------------------------- page: test-set explorer
def page_explorer():
    st.header("🧪 Test-Set Explorer")
    st.caption("The real 2,000-text test split — sample it and compare the model "
               "with the gold labels. (Official scores come from the full test set.)")
    metrics = load_json("metrics.json")
    key = st.session_state["model"]
    col1, col2 = st.columns([1, 2])
    n = col1.slider("Sample size", 10, 300, 100, step=10, key="n_sample")
    only_wrong = col2.checkbox("Show only incorrect predictions", key="only_wrong")
    if st.button("Sample & predict", type="primary", key="sample"):
        df = load_test_data().sample(n=n, random_state=42).reset_index(drop=True)
        pipe = load_models()[key]
        rows = predict_many(pipe, df["text"].tolist())
        df["predicted"] = [r[0] for r in rows]
        df["confidence"] = [round(r[1], 4) for r in rows]
        df["correct"] = df["predicted"] == df["label"].map(lambda i: LABELS[int(i)])
        view = df[["text", "label", "predicted", "correct", "confidence"]].rename(
            columns={"label": "true (id)"})
        if only_wrong:
            view = view[~view["correct"]]
            if view.empty:
                st.info("No incorrect predictions in this sample — try a larger sample.")
                return
        st.dataframe(view, width="stretch", hide_index=True)
        acc = view["correct"].mean() if not only_wrong else None
        official = metrics[key]["accuracy"]
        if acc is not None:
            st.metric("Accuracy on this sample", f"{acc:.1%}",
                      f"official test accuracy: {official:.1%}")
        else:
            st.caption(f"Showing the incorrect subset · official test accuracy of this "
                       f"model: {official:.1%}")

# --------------------------------------------------------- page: model insights
def page_insights():
    st.header("📊 Model Insights")
    metrics = load_json("metrics.json")
    ea = load_json("error_analysis.json")
    best = metrics["__best__"]

    st.subheader("Model comparison — test set (n = 2,000)")
    comp = pd.DataFrame([{
        "model": MODEL_INFO[k][0], "type": MODEL_INFO[k][1],
        "accuracy": round(m["accuracy"], 3), "macro-F1": round(m["macro_f1"], 3),
    } for k, m in metrics.items() if k in MODEL_INFO])
    st.dataframe(comp.style.apply(
        lambda r: ["background:#FBEADD;font-weight:600" if r["type"].endswith("BEST") else ""
                   for _ in r], axis=1), width="stretch", hide_index=True)
    st.caption(f"Takeaway: class-weighted LogReg on TF-IDF n-grams wins — best model "
               f"{metrics[best]['name']} reaches **{metrics[best]['accuracy']:.1%} accuracy / "
               f"{metrics[best]['macro_f1']:.3f} macro-F1**, while the NB baseline collapses to "
               "**0.718 accuracy / 0.495 macro-F1** on the rare classes.")

    st.subheader("Controlled experiment — n-gram range (validation only)")
    ce = metrics["__controlled_experiment__"]
    cols = st.columns(len(ce["val_macro_f1_by_ngram"]))
    for col, (rng, f1) in zip(cols, ce["val_macro_f1_by_ngram"].items()):
        star = " ⭐ chosen" if list(map(int, rng.strip("()").split(","))) == ce["best_ngram"] else ""
        col.metric(f"ngrams {rng}", f"{f1:.4f}", star or None)
    st.caption(ce["description"])

    st.subheader(f"Per-class performance — {MODEL_INFO[best][0]}")
    pc = pd.DataFrame(metrics[best]["per_class"]).T[
        ["support", "precision", "recall", "f1"]].round(3).reset_index(names="emotion")
    st.dataframe(pc, width="stretch", hide_index=True)

    st.subheader("Confusion matrix (best model)")
    left, right = st.columns([1, 2])
    left.image(FIG_DIR / "fig4_confusion_matrix.png", caption="rows = true class")
    cm = pd.DataFrame(ea["confusion_matrix_true_norm"], index=ea["labels"],
                      columns=ea["labels"]).round(2)
    right.markdown("**Row-normalised confusion matrix** (largest leaks: "
                   "joy → love 0.079 · fear → surprise 0.067)")
    right.dataframe(cm, width="stretch")

    st.subheader("Error analysis — what the model gets wrong")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Errors collected", ea["n_collected_errors"])
    c2.metric("Cases documented", ea["n_reported_examples"])
    c3.metric("Error types", len(ea["error_type_counts"]))
    c4.metric("Best model", MODEL_INFO[ea["best_model"]][0])
    type_cards = st.columns(len(ea["error_type_counts"]))
    for col, (tname, cnt) in zip(type_cards, sorted(ea["error_type_counts"].items(),
                                                    key=lambda kv: -kv[1])):
        col.metric(tname, f"{cnt} ({cnt / ea['n_collected_errors']:.0%})")
    with st.expander("The 14 documented error cases (all members examined ≥ 2 errors)"):
        for i, ex in enumerate(ea["examples"], 1):
            with st.expander(f"#{i} · {ex['error_type']} · examined by {ex['examined_by']}"):
                st.markdown(f"> {ex['text']}")
                st.markdown(f"TRUE {chip(ex['true'])} → PRED {chip(ex['pred'])}",
                            unsafe_allow_html=True)
                st.write(ex["explanation"])

    st.subheader("Data exploration figures")
    for fig, cap in [("fig1_emotion_distribution.png", "Emotion distribution — "
                      "joy : surprise ≈ 9.4 : 1 imbalance"),
                     ("fig2_text_length.png", "Text length — short, single-sentence texts"),
                     ("fig3_distinctive_words.png", "Distinctive words per emotion (log-odds)")]:
        with st.expander(cap):
            st.image(FIG_DIR / fig)

# ------------------------------------------------------------ page: about/deploy
def page_about():
    st.header("ℹ️ About & Deploy")
    st.markdown(
        "**EmoLens** was built by Group Excel Sharing for CBS4702. Training "
        "pipeline: `scripts/train_all.py` (seed 42); this app only *serves* the "
        "saved artifacts — no retraining at runtime. A richer Flask UI (games, "
        "music, document analyzer) lives in `web/`.")
    st.markdown("#### Run locally")
    st.code("pip install -r requirements.txt\nstreamlit run app.py", language="bash")
    st.markdown("#### Get a free, permanent public link (Streamlit Community Cloud)")
    st.markdown(
        "1. Push this folder to a GitHub repository (see README §6.2 for the exact commands)\n"
        "2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub\n"
        "3. **Create app** → select this repo, branch `main`, main file path `app.py`\n"
        "4. **Deploy** — first build takes ~3–5 minutes, then your URL "
        "(`https://<app>.streamlit.app`) stays live; every push to `main` redeploys.\n\n"
        "No secrets or API keys are required — inference is fully offline.")
    st.markdown("#### Tech stack")
    st.markdown("Python · scikit-learn (LinearSVC-family pipelines, TF-IDF) · "
                "pandas/parquet · joblib · Streamlit · Flask (web/)")
    st.caption("Vibe-coding disclosure: parts of the UI were built with an AI coding "
               "assistant in agent mode; the group re-ran scripts/train_all.py to "
               "verify every metric shown here.")

# ------------------------------------------------------------------- main app
st.set_page_config(page_title="EmoLens — Emotion Classification",
                   page_icon="🔎", layout="wide", initial_sidebar_state="expanded")

with st.sidebar:
    st.title("🔎 EmoLens")
    st.caption("Emotion classification · CBS4702")
    best_key = load_json("metrics.json")["__best__"]
    keys = [best_key] + [k for k in MODEL_INFO if k != best_key]
    st.session_state.setdefault("model", best_key)
    model_key = st.selectbox(
        "Model", keys,
        format_func=lambda k: f"{MODEL_INFO[k][0]}  ({MODEL_INFO[k][1]})",
        key="model")
    st.divider()
    page = st.radio("Go to", PAGES, label_visibility="collapsed", key="nav")
    st.caption("sadness · joy · love · anger · fear · surprise")

{"🏠 Home": page_home, "🔎 Sentence Analyzer": page_sentence,
 "📄 Batch Analyzer": page_batch, "🧪 Test-Set Explorer": page_explorer,
 "📊 Model Insights": page_insights, "ℹ️ About & Deploy": page_about}[page]()
