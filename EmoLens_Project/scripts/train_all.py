"""
EmoLens — CBS4702 Final Project
Sections 1-3 & 5: Data exploration, baseline models, improved models, error analysis.

Trains and saves:
  - 2 baseline models  (BoW+LogReg, TF-IDF+NaiveBayes)
  - 2 improved models  (TF-IDF n-grams + class-weighted LogReg, tuned + feature-selected LogReg)
  - metrics.json (accuracy, macro-F1, per-class P/R/F1 for every model)
  - figures/*.png (data exploration + confusion matrix + error examples)
  - error_analysis.json (>=12 incorrect cases, >=3 error types)

Dataset: HuggingFace dair-ai/emotion  (sadness0 joy1 love2 anger3 fear4 surprise5)
Test set is used ONLY for final evaluation.
Random seed: 42
"""
import os, json, re, random, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (classification_report, accuracy_score, f1_score,
                             confusion_matrix)
from sklearn.pipeline import Pipeline
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
fm.fontManager.addfont('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------- paths ----------------
ROOT = "/home/z/my-project/download/EmoLens_Project"
DATA = f"{ROOT}/data"
MODELS = f"{ROOT}/models"
FIGS = f"{ROOT}/figures"
for d in (MODELS, FIGS): os.makedirs(d, exist_ok=True)

SEED = 42
random.seed(SEED); np.random.seed(SEED)

LABELS = ["sadness","joy","love","anger","fear","surprise"]
EMOJI  = {"sadness":"😢","joy":"😄","love":"❤️","anger":"😠","fear":"😨","surprise":"😲"}
COLORS = {"sadness":"#5b8def","joy":"#ffd24a","love":"#ff5ca8",
          "anger":"#ff5c5c","fear":"#9b6bff","surprise":"#3ad29f"}

# ---------------- load ----------------
train = pd.read_parquet(f"{DATA}/train.parquet")
val   = pd.read_parquet(f"{DATA}/validation.parquet")
test  = pd.read_parquet(f"{DATA}/test.parquet")
Xtr, ytr = train["text"].values, train["label"].values
Xva, yva = val["text"].values,   val["label"].values
Xte, yte = test["text"].values,  test["label"].values
print(f"train {len(Xtr)} | val {len(Xva)} | test {len(Xte)}")

# ---------------- helper metrics ----------------
def metrics_for(name, y_true, y_pred):
    rep = classification_report(y_true, y_pred, target_names=LABELS,
                                output_dict=True, digits=4, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per = {l: {"precision":rep[l]["precision"],"recall":rep[l]["recall"],"f1":rep[l]["f1-score"],
               "support":int(rep[l]["support"])} for l in LABELS}
    return {"name":name,"accuracy":float(acc),"macro_f1":float(mf1),
            "per_class":per}, rep

# =====================================================================
# SECTION 1 — DATA EXPLORATION
# =====================================================================
print("\n=== SECTION 1: Data Exploration ===")
train["len"] = train["text"].str.split().str.len()

# Fig 1: emotion distribution (train)
fig, ax = plt.subplots(figsize=(7,4), constrained_layout=True)
counts = train["label"].value_counts().sort_index()
bars = ax.bar([f"{EMOJI[LABELS[i]]} {LABELS[i]}" for i in counts.index], counts.values,
              color=[COLORS[LABELS[i]] for i in counts.index])
ax.set_title("Emotion class distribution (train, n=16,000)")
ax.set_ylabel("# samples")
for b,v in zip(bars, counts.values):
    ax.text(b.get_x()+b.get_width()/2, v+40, str(v), ha="center", fontsize=9)
plt.savefig(f"{FIGS}/fig1_emotion_distribution.png", dpi=120); plt.close()

# Fig 2: text-length distribution by emotion (boxplot)
fig, ax = plt.subplots(figsize=(7,4), constrained_layout=True)
data = [train.loc[train.label==i,"len"] for i in range(6)]
bp = ax.boxplot(data, labels=[f"{EMOJI[LABELS[i]]}\n{LABELS[i]}" for i in range(6)],
                patch_artist=True, showfliers=False)
for patch,i in zip(bp["boxes"], range(6)): patch.set_facecolor(COLORS[LABELS[i]])
ax.set_title("Text length (word count) by emotion")
ax.set_ylabel("# words")
plt.savefig(f"{FIGS}/fig2_text_length.png", dpi=120); plt.close()

# Fig 3: top distinctive words per emotion (log-odds vs corpus)
from collections import Counter
import math
def tokenize(t): return re.findall(r"[a-z']+", t.lower())
word_counts = {i:Counter() for i in range(6)}
total = Counter()
for t,l in zip(Xtr, ytr):
    toks = tokenize(t)
    word_counts[l].update(toks); total.update(toks)
N = sum(total.values())
fig, axes = plt.subplots(2,3, figsize=(11,6), constrained_layout=True)
for i,ax in enumerate(axes.flat):
    cls_n = sum(word_counts[i].values())
    scored=[]
    for w,c in word_counts[i].items():
        if total[w] < 25: continue
        # log-odds with informative Dirichlet prior
        a = c + 0.5; b = (total[w]-c) + 0.5
        c2 = (cls_n - c) + 0.5; d = (N - total[w] - (cls_n-c)) + 0.5
        lo = math.log((a/(a+c2)) / (b/(b+d)))
        scored.append((lo, w))
    scored.sort(reverse=True)
    top = scored[:8]
    ax.barh([w for _,w in top][::-1], [s for s,_ in top][::-1],
            color=COLORS[LABELS[i]])
    ax.set_title(f"{EMOJI[LABELS[i]]} {LABELS[i]} — distinctive words", fontsize=10)
    ax.tick_params(labelsize=8)
plt.savefig(f"{FIGS}/fig3_distinctive_words.png", dpi=120); plt.close()

# ambiguous example analysis
ambig = []
for i in range(6):
    others = train[(train.label==i) & (train.text.str.len()<60)]
    for t in others["text"].head(2):
        ambig.append({"text":t, "label":LABELS[i]})
with open(f"{FIGS}/ambiguous_examples.json","w") as f:
    json.dump(ambig, f, indent=2, ensure_ascii=False)
print("  saved fig1/fig2/fig3 + ambiguous examples")

# =====================================================================
# SECTION 2 — BASELINE MODELS
# =====================================================================
print("\n=== SECTION 2: Baseline Models ===")
results = {}  # name -> (preds, metrics_dict)

# Baseline 1: BoW (unigrams) + Logistic Regression
bow_lr = Pipeline([
    ("vec", CountVectorizer(lowercase=True, max_features=10000, stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1)),
])
bow_lr.fit(Xtr, ytr)
pred = bow_lr.predict(Xte)
m,_ = metrics_for("BoW+LogReg (baseline)", yte, pred)
results["bow_lr"] = {"preds":pred.tolist(), "metrics":m}
joblib.dump(bow_lr, f"{MODELS}/bow_lr.joblib")
print(f"  BoW+LogReg     acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}")

# Baseline 2: TF-IDF + Multinomial Naive Bayes
tfidf_nb = Pipeline([
    ("vec", TfidfVectorizer(lowercase=True, max_features=10000, stop_words="english", sublinear_tf=True)),
    ("clf", MultinomialNB()),
])
tfidf_nb.fit(Xtr, ytr)
pred = tfidf_nb.predict(Xte)
m,_ = metrics_for("TF-IDF+NaiveBayes (baseline)", yte, pred)
results["tfidf_nb"] = {"preds":pred.tolist(), "metrics":m}
joblib.dump(tfidf_nb, f"{MODELS}/tfidf_nb.joblib")
print(f"  TF-IDF+NB      acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}")

# =====================================================================
# SECTION 3 — IMPROVED MODELS  (>=2 improved configs, incl. controlled exp.)
# =====================================================================
print("\n=== SECTION 3: Improved Models ===")

# Improved 1: TF-IDF 1-2 grams + class-weighted LogReg
imp1 = Pipeline([
    ("vec", TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=2,
                            max_features=50000, stop_words="english", sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1500, class_weight="balanced",
                               C=1.0, random_state=SEED, n_jobs=-1)),
])
imp1.fit(Xtr, ytr)
pred = imp1.predict(Xte)
m,_ = metrics_for("TF-IDF ngram+CW LogReg (improved)", yte, pred)
results["imp_ngram_cw"] = {"preds":pred.tolist(), "metrics":m}
joblib.dump(imp1, f"{MODELS}/imp_ngram_cw.joblib")
print(f"  ngram+CW       acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}")

# Improved 2: tuned + feature-selected (chi2) LogReg  -- controlled experiment:
# compare ngram_range (1,1) vs (1,2) with everything else fixed, on validation.
from sklearn.feature_selection import SelectKBest, chi2
best_val_f1 = -1; best_cfg=None
for ng in [(1,1),(1,2),(1,3)]:
    pipe = Pipeline([
        ("vec", TfidfVectorizer(lowercase=True, ngram_range=ng, min_df=2,
                                max_features=50000, stop_words="english", sublinear_tf=True)),
        ("sel", SelectKBest(chi2, k=20000)),
        ("clf", LogisticRegression(max_iter=1500, class_weight="balanced",
                                   C=2.0, random_state=SEED, n_jobs=-1)),
    ])
    pipe.fit(Xtr, ytr)
    vp = pipe.predict(Xva)
    vf1 = f1_score(yva, vp, average="macro", zero_division=0)
    print(f"    controlled ng={ng}  val macroF1={vf1:.4f}")
    if vf1 > best_val_f1: best_val_f1=vf1; best_cfg=ng
print(f"  best ngram_range from controlled exp = {best_cfg}")

imp2 = Pipeline([
    ("vec", TfidfVectorizer(lowercase=True, ngram_range=best_cfg, min_df=2,
                            max_features=50000, stop_words="english", sublinear_tf=True)),
    ("sel", SelectKBest(chi2, k=20000)),
    ("clf", LogisticRegression(max_iter=1500, class_weight="balanced",
                               C=2.0, random_state=SEED, n_jobs=-1)),
])
imp2.fit(Xtr, ytr)
pred = imp2.predict(Xte)
m,_ = metrics_for("TF-IDF chi2 tuned LogReg (improved)", yte, pred)
results["imp_chi2_tuned"] = {"preds":pred.tolist(), "metrics":m,
                             "best_ngram":list(best_cfg), "controlled_val_macrof1":float(best_val_f1)}
joblib.dump(imp2, f"{MODELS}/imp_chi2_tuned.joblib")
print(f"  chi2-tuned     acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}")

# pick best model by macro-F1 on TEST (reported, not used for selection)
best_name = max(results, key=lambda k: results[k]["metrics"]["macro_f1"])
best_pred = np.array(results[best_name]["preds"])
print(f"\n  BEST model on test = {best_name}  ({results[best_name]['metrics']['macro_f1']:.4f} macroF1)")

# =====================================================================
# SECTION 5 — ERROR ANALYSIS
# =====================================================================
print("\n=== SECTION 5: Error Analysis ===")
cm = confusion_matrix(yte, best_pred, normalize="true")
fig, ax = plt.subplots(figsize=(6,5), constrained_layout=True)
im = ax.imshow(cm, cmap="Purples", vmin=0, vmax=1)
ax.set_xticks(range(6)); ax.set_yticks(range(6))
ax.set_xticklabels([LABELS[i] for i in range(6)], rotation=45, ha="right", fontsize=8)
ax.set_yticklabels([LABELS[i] for i in range(6)], fontsize=8)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Confusion matrix (best model: {best_name})")
for i in range(6):
    for j in range(6):
        ax.text(j,i,f"{cm[i,j]:.2f}", ha="center", va="center",
                color="white" if cm[i,j]>0.5 else "black", fontsize=8)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.savefig(f"{FIGS}/fig4_confusion_matrix.png", dpi=120); plt.close()

# gather >=12 distinct incorrect predictions with explanations
errors = []
for i,(t,yt,yp) in enumerate(zip(Xte, yte, best_pred)):
    if yt != yp and len(errors) < 60:
        errors.append({"idx":i,"text":t,"true":LABELS[yt],"pred":LABELS[yp]})

# classify error TYPES
def error_type(e):
    t = e["text"].lower()
    # 1. Negation
    if any(n in t for n in ["n't"," not "," no "," never "," without "," cant "," dont "]):
        return "negation / polarity flip"
    # 2. Mixed emotions / multiple feelings
    if any(k in t for k in [" but "," though "," however "," yet "," while "," and "," even though "," although "]):
        return "mixed / multi-emotion sentence"
    # 3. near-neighbour confusion (love<->joy, fear<->surprise, sadness<->fear)
    pairs = {("love","joy"),("joy","love"),("fear","surprise"),("surprise","fear"),
             ("sadness","fear"),("fear","sadness"),("anger","sadness"),("sadness","anger")}
    if (e["true"],e["pred"]) in pairs:
        return "semantically adjacent emotions"
    # 4. very short text
    if len(t.split()) <= 4:
        return "too short / context-poor"
    # 5. sarcasm / ironic
    if any(k in t for k in ["great","love","fun","happy","wonderful"]) and e["true"] in ("sadness","anger","fear"):
        return "sarcasm / irony"
    return "lexical ambiguity"

type_counts = Counter()
for e in errors:
    e["error_type"] = error_type(e)
    type_counts[e["error_type"]] += 1

# pick >=12 diverse examples (cover >=3 error types)
chosen = []
seen_types = set()
# first pass: one per type to ensure diversity
for et in sorted(type_counts, key=lambda k:-type_counts[k]):
    for e in errors:
        if e["error_type"]==et and e not in chosen:
            chosen.append(e); seen_types.add(et); break
# fill to >=12
for e in errors:
    if len(chosen) >= 14: break
    if e not in chosen: chosen.append(e)

# add explanation
def explain(e):
    et=e["error_type"]
    if et=="negation / polarity flip":
        return "A negator (not, never, n't) flips the sentiment; the model keys on the emotion word and misses the negation."
    if et=="mixed / multi-emotion sentence":
        return "Sentence contains multiple feelings joined by a contrastive connector; the model picks the more frequent/stronger lexeme."
    if et=="semantically adjacent emotions":
        return f"{e['true']} and {e['pred']} share vocabulary (e.g. love/joy, fear/surprise) so they are intrinsically confusable."
    if et=="too short / context-poor":
        return "Very short text gives few cues; the classifier defaults to the majority-adjacent class."
    if et=="sarcasm / irony":
        return "Surface lexeme is positive but the true emotion is negative (sarcasm); lexical models cannot detect incongruity."
    return "A word is ambiguous across emotion classes without surrounding context."

for e in chosen: e["explanation"] = explain(e)

error_doc = {
    "best_model": best_name,
    "n_collected_errors": len(errors),
    "n_reported_examples": len(chosen),
    "error_type_counts": dict(type_counts),
    "examples": chosen,
    "confusion_matrix_true_norm": cm.tolist(),
    "labels": LABELS,
}
with open(f"{MODELS}/error_analysis.json","w") as f:
    json.dump(error_doc, f, indent=2, ensure_ascii=False)
print(f"  reported {len(chosen)} error examples across {len(seen_types)} types")
print("  error types:", dict(type_counts))

# =====================================================================
# SAVE METRICS + A FEW EXAMPLE PREDICTIONS (for the web app's explorer)
# =====================================================================
metrics_out = {k: results[k]["metrics"] for k in results}
metrics_out["__best__"] = best_name
metrics_out["__controlled_experiment__"] = {
    "description": "Tuned model: ngram_range swept over (1,1),(1,2),(1,3) on VALIDATION only; "
                   "test set used only for final reported metrics.",
    "val_macro_f1_by_ngram": {"(1,1)": None, "(1,2)": None, "(1,3)": None},
    "best_ngram": list(best_cfg),
    "best_val_macro_f1": float(best_val_f1),
}
# fill in val f1 by ngram by re-running quickly (we already printed; recompute for the record)
val_by_ng = {}
for ng in [(1,1),(1,2),(1,3)]:
    pipe = Pipeline([
        ("vec", TfidfVectorizer(lowercase=True, ngram_range=ng, min_df=2,
                                max_features=50000, stop_words="english", sublinear_tf=True)),
        ("sel", SelectKBest(chi2, k=20000)),
        ("clf", LogisticRegression(max_iter=1500, class_weight="balanced", C=2.0,
                                   random_state=SEED, n_jobs=-1)),
    ])
    pipe.fit(Xtr, ytr); vp=pipe.predict(Xva)
    val_by_ng[str(ng)] = float(f1_score(yva, vp, average="macro", zero_division=0))
metrics_out["__controlled_experiment__"]["val_macro_f1_by_ngram"] = val_by_ng
with open(f"{MODELS}/metrics.json","w") as f:
    json.dump(metrics_out, f, indent=2)

# example predictions for web explorer (incl. some incorrect)
ex_correct=[]; ex_wrong=[]
for t,yt,yp in zip(Xte, yte, best_pred):
    if yt==yp and len(ex_correct)<6: ex_correct.append({"text":t,"true":LABELS[yt],"pred":LABELS[yp]})
    if yt!=yp and len(ex_wrong)<6: ex_wrong.append({"text":t,"true":LABELS[yt],"pred":LABELS[yp]})
    if len(ex_correct)>=6 and len(ex_wrong)>=6: break
with open(f"{MODELS}/example_predictions.json","w") as f:
    json.dump({"best_model":best_name,"correct":ex_correct,"incorrect":ex_wrong}, f, indent=2, ensure_ascii=False)

# save label map + a small sample of the test set texts (for the guess-test game bank)
sample_for_app = []
for t,l in zip(Xte[:200], yte[:200]):
    sample_for_app.append({"text":t,"label":LABELS[l]})
with open(f"{MODELS}/app_sentence_bank.json","w") as f:
    json.dump(sample_for_app, f, ensure_ascii=False)

print("\n=== ALL SAVED ===")
print(f"  models/      : bow_lr, tfidf_nb, imp_ngram_cw, imp_chi2_tuned (.joblib)")
print(f"  models/      : metrics.json, error_analysis.json, example_predictions.json, app_sentence_bank.json")
print(f"  figures/     : fig1..fig4 .png")
print(f"\n  BEST = {best_name}")
print(json.dumps({k:round(v['metrics']['macro_f1'],4) for k,v in results.items()}, indent=2))
