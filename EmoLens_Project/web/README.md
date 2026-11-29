# EmoLens Web Application

Section 6 of the CBS4702 Final Project — an interactive emotion-classification
web app that loads the saved sklearn model artifacts and serves a single-file UI.

## Run

```bash
# from the EmoLens_Project/web/ directory
python app.py
# → open http://127.0.0.1:5000
```

Requirements: `flask`, `joblib`, `scikit-learn`, `numpy` (see top-level
`requirements.txt`).

## What it does

The UI (`index.html`) has six views:

1. **Home** — intro, the six emotions, feature overview, background-music panel
   with theme switcher (generative Web Audio; no audio files).
2. **Sentence Analyzer** — type a sentence → live emotion label + confidence,
   full six-emotion score bars, and a generated conclusion. Real-time preview
   while typing.
3. **Document Analyzer** — paste or upload `.txt`; every sentence is split,
   classified, and shown in a table with its own emotion + conclusion, plus an
   emotion-distribution pie, a word cloud, and an overall conclusion.
4. **Emoji Game** — an emoji appears; type a sentence matching its emotion; a
   circular gauge shows the match %; ≥70% triggers fireworks.
5. **Guess Test** — a random sentence shows; pick the emotion from six options;
   correct answers trigger fireworks and show how the classifier agreed.
6. **Insights** — emotion distribution, per-class F1, confusion matrix
   (loaded live from the backend), example-prediction explorer (filterable to
   incorrect), and a model-comparison table.
7. **API & Tools** — batch classify, custom label library, model selector,
   usage statistics, history with before/after comparison, and a documented
   `window.EmoAPI` programmatic interface.

## Backend endpoints

| Method | Path | Body / params | Returns |
|---|---|---|---|
| GET  | `/` | — | `index.html` UI |
| POST | `/api/predict` | `{text, model?}` | `{label,id,confidence,scores,model,latency_ms}` |
| POST | `/api/predict_batch` | `{texts:[...], model?}` | `{model,count,results:[...]}` |
| GET  | `/api/models` | — | `{models:[...],default,best}` |
| GET  | `/api/metrics` | — | full `metrics.json` |
| GET  | `/api/examples` | — | `{correct:[...],incorrect:[...]}` |
| GET  | `/api/errors` | — | error-analysis cases + confusion matrix |
| GET  | `/api/figures/<name>` | — | PNG |

**Empty / invalid input** returns HTTP 400 with a JSON message; the UI shows a
toast and disables prediction.

## Model keys

| Key | Model | Type |
|---|---|---|
| `baseline-bow` | BoW + LogReg | Baseline |
| `baseline-nb` | TF-IDF + Multinomial NB | Baseline |
| `improved` | TF-IDF 1-2 grams + CW LogReg | Improved |
| `improved-tuned` | TF-IDF 1-3 grams + chi2 + tuned LogReg | Improved · **best** |

The default model is the best-on-test (`improved-tuned`).

## Offline fallback

If `index.html` is opened directly as a file (no Flask), the UI automatically
detects that the backend is unavailable and falls back to an in-browser lexicon
classifier so every view still works. The badge shows "offline" instead of "live".
This makes the file usable for quick demos without starting the server.

## Programmatic API (browser console)

```js
await EmoAPI.classifyAsync("I'm thrilled!")        // live sklearn prediction
EmoAPI.classify("I'm thrilled!")                   // sync offline fallback
await EmoAPI.classifyBatchAsync(["hi","ouch"])
EmoAPI.setModel("improved-tuned")
EmoAPI.getLabels()  // ["sadness","joy","love","anger","fear","surprise"]
EmoAPI.backendAvailable()  // true | false | null
```
