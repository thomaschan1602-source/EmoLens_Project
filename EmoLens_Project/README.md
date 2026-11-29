# EmoLens — Emotion Classification (CBS4702 Final Project)

An end-to-end emotion-classification system for the six-label
`dair-ai/emotion` dataset (sadness / joy / love / anger / fear / surprise),
covering data exploration, baseline + improved models, error analysis, and two
interactive front-ends: a one-file **Streamlit** app (`app.py`, ready for a free
permanent deployment on Streamlit Community Cloud) and a rich single-page
**Flask** UI (`web/`).

**Group:** Group Excel Sharing · **Course:** CBS4702 · **Date:** 2026-11-27

---

## 1. Project structure

```
EmoLens_Project/
├── README.md                      ← this file
├── requirements.txt               ← Python dependencies
├── app.py                         ← Streamlit app (root — deploy to Streamlit Cloud)
├── .streamlit/config.toml         ← Streamlit theme & server config
├── .gitignore
├── data/                          ← dair-ai/emotion parquet splits
│   ├── train.parquet   (16,000)
│   ├── validation.parquet (2,000)
│   └── test.parquet    (2,000)
├── scripts/
│   └── train_all.py               ← Sections 1–3 & 5: explore, train, analyse
├── notebooks/
│   └── EmoLens_analysis.ipynb     ← narrative notebook version of the pipeline
├── models/                        ← saved artifacts (load & serve, no retraining)
│   ├── bow_lr.joblib              ← baseline 1
│   ├── tfidf_nb.joblib            ← baseline 2
│   ├── imp_ngram_cw.joblib        ← improved 1
│   ├── imp_chi2_tuned.joblib      ← improved 2 (BEST)
│   ├── metrics.json               ← all metrics + controlled experiment
│   ├── error_analysis.json        ← ≥12 error cases + error types
│   ├── example_predictions.json   ← correct + incorrect examples
│   └── app_sentence_bank.json     ← sentence bank for the guess-test game
├── figures/                       ← data-exploration + confusion-matrix PNGs
│   ├── fig1_emotion_distribution.png
│   ├── fig2_text_length.png
│   ├── fig3_distinctive_words.png
│   └── fig4_confusion_matrix.png
├── web/                           ← Section 6: interactive web application
│   ├── app.py                     ← Flask backend (loads joblib models)
│   ├── index.html                 ← single-file UI (home/sentence/document/
│   │                                game/test/insights/API&tools)
│   ├── models/  figures/  data/   ← copies for a self-contained web folder
│   └── README.md
└── report/
    ├── Project_Report.pdf         ← ≤10-page report
    ├── Individual_Contributions.md← Section 7 appendix
    └── screenshots/               ← app screenshots (add before submission)
```

---

## 2. Results summary (test set, seed = 42)

| Model | Type | Accuracy | Macro-F1 |
|---|---|---|---|
| BoW + Logistic Regression | Baseline | 0.886 | 0.837 |
| TF-IDF + Multinomial NB | Baseline | 0.718 | 0.495 |
| TF-IDF + n-grams + CW LogReg | Improved | 0.893 | 0.857 |
| **TF-IDF + chi2 + tuned LogReg** | **Improved · BEST** | **0.899** | **0.864** |

**Controlled experiment (validation only):** `ngram_range` swept over
(1,1)→0.8732, (1,2)→0.8780, (1,3)→0.8784 macro-F1. Best = (1,3); test metrics
reported only for the chosen configuration.

---

## 3. Setup & installation

```bash
# 1. Create a virtual environment (Python 3.10+)
python -m venv venv && source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app (repository root)
streamlit run app.py
# → http://localhost:8501

# 4. (Optional) Re-download the dataset — already provided in data/
python -c "from huggingface_hub import hf_hub_download, list_repo_files; \
  [hf_hub_download('dair-ai/emotion', f'split/{s}-00000-of-00001.parquet', repo_type='dataset') for s in ['train','validation','test']]"
```

---

## 4. Reproducing the experiments

```bash
# Sections 1–3 & 5: data exploration, baselines, improved models, error analysis
python scripts/train_all.py
```

This re-trains all four models, writes figures and artifacts into
`models/` and `figures/`, and prints the metrics table. Random seed = 42 is
fixed in the script. The test set is used **only** for final evaluation
(model/prompt selection uses the validation set).

To run the narrative notebook instead:

```bash
jupyter notebook notebooks/EmoLens_analysis.ipynb
```

---

## 5. Running the Flask web application (rich UI)

```bash
cd web
python app.py
# → open http://127.0.0.1:5000
```

The Flask backend loads the four saved `.joblib` models once at startup and
serves the single-file `index.html` UI. Endpoints:

| Method | Path | Description |
|---|---|---|
| GET  | `/` | The EmoLens UI |
| POST | `/api/predict` | `{text, model?}` → `{label,id,confidence,scores,model}` |
| POST | `/api/predict_batch` | `{texts:[...], model?}` → `{results:[...]}` |
| GET  | `/api/models` | available models + metrics + default |
| GET  | `/api/metrics` | full metrics.json |
| GET  | `/api/examples` | correct + incorrect example predictions |
| GET  | `/api/errors` | error-analysis cases + confusion matrix |
| GET  | `/api/figures/<name>` | data-exploration / confusion PNGs |

**Empty / invalid input** is handled: `/api/predict` returns HTTP 400 with a
message for blank text or an unknown model key; the UI disables prediction and
shows a toast.

**Offline fallback:** if `index.html` is opened directly as a file (no Flask),
the UI automatically falls back to an in-browser lexicon classifier so all
views still work — the badge shows "offline" instead of "live".

### Programmatic API (from the browser console)

```js
EmoAPI.classify("I'm thrilled!")              // sync offline fallback
await EmoAPI.classifyAsync("I'm thrilled!")   // live sklearn prediction
await EmoAPI.classifyBatchAsync(["hi","ouch"])
EmoAPI.setModel("improved-tuned")
EmoAPI.getLabels()  // ["sadness","joy","love","anger","fear","surprise"]
```

---

## 6. Streamlit app — run locally & deploy online (free permanent link)

The repo ships **two front-ends**: the rich single-page Flask UI in `web/` and
a one-file **Streamlit** app at the repository root (`app.py`), prepared for
[Streamlit Community Cloud](https://share.streamlit.io) — the fastest way to
get a free, permanent public URL.

### 6.1 Run locally (2 minutes)

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                              # → http://localhost:8501
```

The app loads the committed `.joblib` pipelines relative to its own file, so it
works from any working directory; no secrets or API keys are needed.

### 6.2 Push the project to GitHub (~5 minutes)

1. On github.com create an **empty** repository (e.g. `EmoLens`) — public is
   easiest for Streamlit Cloud; do **not** initialise it with a README.
2. Inside the unzipped `EmoLens_Project/` folder:

```bash
git init
git add .
git commit -m "EmoLens: emotion classification — models, metrics, Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/EmoLens.git
git push -u origin main
```

Authenticate when prompted (browser popup or a personal-access token).
The repo is ≈ 14 MB (models + data are committed on purpose so the app runs
without retraining) — no Git LFS required.

### 6.3 Deploy on Streamlit Community Cloud (free, permanent URL)

1. Go to **share.streamlit.io** → **Sign up / Sign in with GitHub** and authorise.
2. Click **Create app** (or **New app**) → pick your `EmoLens` repository, branch `main`.
3. **Main file path:** `app.py` · App URL: e.g. `emolens` →
   `https://emolens-<suffix>.streamlit.app`
4. Click **Deploy**. The first build installs `requirements.txt` (~3–5 minutes);
   live logs appear under **Manage app**.

That URL is yours for good — as long as the GitHub repo exists, the app stays
deployed. Every `git push` to `main` triggers an automatic redeploy; idle
community apps sleep after a period of inactivity and wake on the next visit
(~30–60 s cold start).

### 6.4 Alternative: Hugging Face Spaces (also free & permanent)

1. huggingface.co → **New Space** → SDK **Streamlit** (public, CPU basic — free).
2. Push/upload the same files (`app.py`, `requirements.txt`, `models/`,
   `figures/`, `data/`, plus `.streamlit/`).
3. Your Space URL (`https://huggingface.co/spaces/<user>/emolens`) stays live
   and restarts itself — a good second hosting home for an ML demo.

### 6.5 Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'streamlit'` | `pip install -r requirements.txt` from the repo root (Cloud: confirm the file is committed) |
| Models fail to load locally | run `streamlit run app.py` from the repo root so relative `models/` paths resolve |
| Cloud build fails | open **Manage app → logs**; usually a file that wasn't `git add`ed |
| Private repo on Community Cloud | grant Streamlit access to the repo when authorising, or make the repo public |
| App seems asleep | free community apps sleep when idle; the next visit cold-starts them |

---

## 7. Reproducibility notes

- **Random seed:** `42` (set in `scripts/train_all.py`).
- **Dataset:** HuggingFace `dair-ai/emotion`, parquet splits in `data/`.
- **No API keys** are required or submitted (the LLM-based section is optional
  and was not used).
- **Test set** is used only for the final reported metrics; the controlled
  n-gram experiment uses the validation set.
- All numbers in `models/metrics.json` are regenerated by re-running
  `scripts/train_all.py`.

---

## 8. Deliverables checklist

- [x] Code: `scripts/train_all.py`, `notebooks/EmoLens_analysis.ipynb`,
      `web/app.py`, `web/index.html`
- [x] Saved model artifacts: `models/*.joblib`
- [x] `requirements.txt` + README install/launch instructions
- [x] Web applications: Flask UI (`web/`) + Streamlit app (`app.py`, deploy-ready)
- [x] Deployment guide for GitHub + Streamlit Community Cloud (README §6)
- [x] Project Report (`report/Project_Report.pdf`, ≤10 pages)
- [x] Individual Contributions Appendix (`report/Individual_Contributions.md`)
- [x] Presentation slides (separate `.pptx`)
- [ ] Screenshots + ≤3-min screen recording (add before final submission)

---

## 9. License & data

Dataset: `dair-ai/emotion` (Apache-2.0 / CC-BY). Code is the group's own work.
