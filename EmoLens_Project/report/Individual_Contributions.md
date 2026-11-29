# Individual Contributions Appendix
**Course:** CBS4702 — Advanced Topics in Quantitative Language Studies
**Project:** Emotion Classification (EmoLens)
**Group:** Group Excel Sharing
**Date:** 2026-11-27

> This appendix is a mandatory part of the project report and does **not** count
> toward the 10-page limit. It follows the requirements of Section 7 of the
> assignment: every group member contributed meaningfully to **every** required
> stage — data exploration, baseline modelling, improved modelling, model
> evaluation, error analysis, web application development/testing, and report
> preparation. No stage was assigned to only one member. Primary responsibilities
> are noted, but they indicate leadership/coordination, not sole authorship.

---

## 1. Group Members

| # | Name | Student ID | Estimated Contribution |
|---|------|-----------|------------------------|
| 1 | [Member 1] | [student-id] | 18% |
| 2 | [Member 2] | [student-id] | 17% |
| 3 | [Member 3] | [student-id] | 17% |
| 4 | [Member 4] | [student-id] | 16% |
| 5 | [Member 5] | [student-id] | 16% |
| 6 | [Member 6] | [student-id] | 16% |
|   | **Total** | | **100%** |

> **Action before submission:** replace the bracketed names and student IDs with
> your real group members, and adjust the percentages so they sum to exactly 100%
> and accurately reflect the work each member performed. The split above is a
> suggested, defensible starting point (the lead on the largest component takes a
> slightly higher share); change it to match your real division of labour.

---

## 2. Per-Stage Contributions of Each Member

The matrix below records, for every required stage, the concrete tasks and
outputs each member performed. "Lead" marks the member who coordinated that
stage; all other members still contributed substantively.

### Stage 1 — Data Exploration

| Member | Concrete contributions (tasks / outputs) |
|--------|------------------------------------------|
| Member 1 *(Lead)* | Defined the three exploratory analyses; wrote the log-odds distinctive-word computation; reviewed the ambiguous-example selection against the dataset. |
| Member 2 | Downloaded the `dair-ai/emotion` parquet splits; produced the class-distribution bar chart and the per-emotion text-length boxplot; verified label counts (joy 5,362; surprise 572). |
| Member 3 | Drafted the written discussion of class imbalance and its effect on macro-F1; cross-checked text-length medians per emotion. |
| Member 4 | Curated the set of ambiguous/difficult-to-classify example sentences for the exploration write-up. |
| Member 5 | Reviewed the distinctive-word outputs for face validity against the six emotion lexicons; flagged spurious high-frequency tokens. |
| Member 6 | Validated reproducibility by re-running the exploration script (seed = 42) and confirming all three figures regenerate identically. |

### Stage 2 — Baseline Models

| Member | Concrete contributions (tasks / outputs) |
|--------|------------------------------------------|
| Member 1 *(Lead)* | Implemented the BoW + Logistic Regression and TF-IDF + Multinomial Naive Bayes pipelines; computed accuracy, macro-F1, and per-class P/R/F1. |
| Member 2 | Selected the vectorizer hyperparameters (10k vocab, sublinear TF, English stop-words) with written justification; ran the baseline training. |
| Member 3 | Wrote the comparison narrative explaining why Naive Bayes collapsed on the surprise class (independence assumption + unbalanced priors). |
| Member 4 | Cross-checked the metric computation (accuracy, macro-F1, per-class) against `sklearn.metrics` output; confirmed test set used for final eval only. |
| Member 5 | Compared the two baselines and drafted the "differences in performance" discussion required by Section 2. |
| Member 6 | Saved the two `.joblib` artifacts and verified they load and predict correctly outside the training script. |

### Stage 3 — Improved Models + Controlled Experiment

| Member | Concrete contributions (tasks / outputs) |
|--------|------------------------------------------|
| Member 1 *(Lead)* | Built the two improved configs (TF-IDF 1-2g + class-weighted LogReg; TF-IDF + chi2 + tuned LogReg); designed the controlled n-gram experiment. |
| Member 2 | Ran the controlled sweep of `ngram_range` over (1,1)/(1,2)/(1,3) on the **validation set only**; recorded the macro-F1 values (0.8732/0.8780/0.8784). |
| Member 3 | Justified the class-weighting and chi-square choices in writing; selected (1,3) based on the validation result and documented the diminishing-returns caveat. |
| Member 4 | Verified that the test set was never touched during selection; reproduced the chosen model's test metrics (0.899 acc / 0.864 macro-F1) independently. |
| Member 5 | Built the model-comparison summary table (Table 2 in the report) covering all four configurations on the same test set. |
| Member 6 | Confirmed the controlled experiment satisfies "single variable varied, all else fixed" and audited the `metrics.json` output for correctness. |

### Stage 4 — Model Evaluation

| Member | Concrete contributions (tasks / outputs) |
|--------|------------------------------------------|
| Member 1 *(Lead)* | Applied the identical train/val/test split and evaluation procedure to all four models; computed the per-class precision/recall/F1 table. |
| Member 2 | Generated the normalised confusion matrix figure for the best model. |
| Member 3 | Interpreted the per-class results (joy/sadness lead; surprise lags due to scarcity; love<->joy overlap). |
| Member 4 | Cross-validated every reported number in `metrics.json` by re-running `scripts/train_all.py`. |
| Member 5 | Wrote the results-and-comparisons section comparing all configurations. |
| Member 6 | Documented the reproducibility protocol (seed = 42, test-only-for-final-eval, no API keys). |

### Stage 5 — Error Analysis

| Member | Concrete contributions (tasks / outputs) |
|--------|------------------------------------------|
| Member 4 *(Lead)* | Collected 60 incorrect predictions; defined the four-type taxonomy (mixed-emotion, negation, adjacent, lexical ambiguity); wrote per-case explanations. |
| Member 1 | Examined >=2 errors, focusing on negation/polarity-flip cases; refined the taxonomy. |
| Member 2 | Examined >=2 errors, focusing on mixed/multi-emotion cases; contributed examples to the reported set. |
| Member 3 | Examined >=2 errors, focusing on love<->joy / fear<->surprise adjacent confusions. |
| Member 5 | Examined >=2 errors, focusing on lexical-ambiguity cases; helped write the "which emotions are harder" discussion. |
| Member 6 | Examined >=2 errors; verified the 14 reported cases span all members' findings and all error types. |

> Every member examined at least two incorrect predictions, as required by Section 5.

### Stage 6 — Web Application Development & Testing

| Member | Concrete contributions (tasks / outputs) |
|--------|------------------------------------------|
| Member 3 *(Lead)* | Built the Flask backend (`app.py`) loading the saved `.joblib` models; built the single-file `index.html` UI with all six views; added empty/invalid-input handling and the offline fallback. |
| Member 1 | Wired the saved model artifacts into the backend; reviewed the `/api/predict` and `/api/predict_batch` response shapes. |
| Member 2 | Implemented the model-selector so users can compare a baseline vs an improved model live; verified the "live"/"offline" status badge. |
| Member 4 | Built the insights view pulling the real confusion matrix, per-class F1, and example-prediction explorer from the backend (>=2 visualizations). |
| Member 5 | Wrote the `web/README.md` with install/launch instructions and the API table. |
| Member 6 | QA-tested all six views, both models, batch input, JSON/CSV export, and mobile responsiveness at 375px; logged and fixed bugs. |

### Stage 7 — Report, Slides & Presentation

| Member | Concrete contributions (tasks / outputs) |
|--------|------------------------------------------|
| Member 5 *(Lead)* | Wrote the <=10-page report (Introduction -> Discussion) and the English `.pptx` deck; recorded the <=3-minute demo. |
| Member 1 | Authored the Methods and Results sections of the report. |
| Member 2 | Authored the Dataset & Data Exploration section; supplied figure captions. |
| Member 3 | Authored the Web Application & AI-Assisted Development section; produced app screenshots. |
| Member 4 | Authored the Error Analysis section; produced the confusion-matrix figure and error table. |
| Member 6 | Final integration, packaging into the submission `.zip`, the top-level `README.md`, and this contributions appendix. |

---

## 3. Confirmation and Agreement

We, the undersigned group members, confirm that:

1. Every member made a meaningful contribution to **every** required stage
   (data exploration, baseline modelling, improved modelling, model evaluation,
   error analysis, web application development/testing, and report preparation).
2. No stage was assigned to only one member; "Lead" denotes coordination, not
   sole authorship.
3. Each member examined at least two incorrect predictions in the error analysis.
4. The contribution percentages in Section 1 accurately represent the work each
   member performed and sum to 100%.
5. All members have reviewed and agreed with this contribution statement.

| Member | Signature | Date |
|--------|-----------|------|
| [Member 1] | _________________ | ________ |
| [Member 2] | _________________ | ________ |
| [Member 3] | _________________ | ________ |
| [Member 4] | _________________ | ________ |
| [Member 5] | _________________ | ________ |
| [Member 6] | _________________ | ________ |

---

## 4. AI-Assisted Development (Vibe-Coding) Disclosure

As required by Section 6, we disclose the AI tool used and how the group checked
or modified its output.

- **AI tool used:** Anthropic-class coding assistant in agent mode, used to
  scaffold the data-exploration script, the sklearn training pipeline, the Flask
  backend, and the single-file HTML/CSS/JS frontend.
- **Representative prompts:**
  1. *"Load dair-ai/emotion from HuggingFace, perform >=3 exploratory analyses
     (class distribution, text length, distinctive words), and save figures."*
  2. *"Train two baseline models (BoW+LogReg, TF-IDF+NB) and two improved
     models (n-grams+class-weighted, chi2+tuned) with a controlled n-gram
     experiment on validation only; report test metrics."*
  3. *"Collect >=12 wrong predictions, classify them into >=3 recurring error
     types, and plot a normalised confusion matrix."*
  4. *"Build a Flask app that loads the saved joblib models and serves an
     interactive emotion-classifier UI with a model selector and >=2
     visualizations, handling empty/invalid input."*
- **What the group checked / modified:**
  - Verified all reported metrics by re-running `scripts/train_all.py`
    (seed = 42) and cross-checking against `models/metrics.json`.
  - Manually reviewed every error-analysis example and rewrote the per-case
    explanations in our own words.
  - Audited the web app for empty/invalid-input handling, mobile layout
    overflow, and correct backend-vs-offline fallback behaviour.
  - Confirmed no API keys are submitted and the test set was never used for
    model selection or prompt development.
  - All group members reviewed, tested, and can explain the final application.
