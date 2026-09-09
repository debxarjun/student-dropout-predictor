# Student Dropout Predictor

Predicts whether a student will **drop out**, **remain enrolled**, or **graduate**,
using academic, demographic, and socioeconomic features — and specifically
measures how much of a naive model's accuracy comes from data leakage.

## Problem Statement

Higher-education institutions want to identify at-risk students early enough
to intervene (counseling, financial aid, tutoring). A model is only useful
for this if it works with information available *early* — not with data
that's only known after the student has effectively already succeeded or
failed. This project builds that early-warning model, and explicitly
quantifies the gap between "realistic early prediction" and "using
information that leaks the answer."

## Dataset

- **Source:** [UCI ML Repository #697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) — Realinho et al., 2021, Polytechnic Institute of Portalegre, Portugal
- **Size:** 4,424 students, 36 raw features
- **Target classes:** `Dropout`, `Enrolled`, `Graduate` (imbalanced — see EDA notebook for exact split)
- **Feature categories:** demographics, family background, admission/academic history, financial status (debtor, scholarship, tuition status), and semester-by-semester academic performance

## Data Cleaning & Leakage Analysis

- No missing values in the raw dataset (verified independently in `basic_cleaning()`, not just taken on faith)
- Checked and removed duplicate rows
- **Leakage identified:** all `"...2nd sem..."` columns (curricular units enrolled/approved/evaluated/grade for the 2nd semester) describe outcomes that are only known *after* the academic year is essentially over. For an early-warning use case, including them means the model is partly just re-reading the answer rather than predicting it.
- To quantify this, every model below is trained and evaluated **twice**:
  - `early_warning` — enrollment-time + 1st semester features only (the realistic, deployable version)
  - `full_with_leakage` — all features, including 2nd semester outcomes (the inflated upper bound)

## Models Compared

*(Fill in after running `python src/train.py` — numbers below are placeholders, replace with your actual output from `reports/metrics.csv`)*

| Feature set | Model | Accuracy | F1 (macro) |
|---|---|---|---|
| early_warning | Logistic Regression | 0.XX | 0.XX |
| early_warning | Random Forest | 0.XX | 0.XX |
| early_warning | XGBoost | 0.XX | 0.XX |
| full_with_leakage | Logistic Regression | 0.XX | 0.XX |
| full_with_leakage | Random Forest | 0.XX | 0.XX |
| full_with_leakage | XGBoost | 0.XX | 0.XX |

**Key finding:** the `full_with_leakage` models score meaningfully higher than
`early_warning` models — that gap *is* the leakage. The `early_warning`
numbers are the ones that would actually mean something in a deployed
early-intervention system; the `full_with_leakage` numbers are what a less
careful project would report as "the" result.

## Confusion Matrices

See `reports/confusion_matrices/*.png` — one per model per feature set.
*(Embed the early_warning RandomForest confusion matrix image here once generated, e.g.:)*

```markdown
![Confusion Matrix](reports/confusion_matrices/early_warning_RandomForest.png)
```

## Feature Importance & Error Analysis

Run `python src/evaluate.py` to generate:
- `reports/feature_importance.png` — top drivers of prediction in the early-warning Random Forest
- `reports/misclassified_examples.csv` — actual misclassified rows, with a breakdown of the most common confusion pairs (e.g., `Enrolled` predicted as `Graduate`)

*(Add 2-3 sentences here once you've looked at the output: which features dominate, and what the most common error pattern is and a plausible reason why.)*

## Limitations

- Dataset is from a single Portuguese institution — findings may not generalize to other countries' education systems or grading conventions.
- Class imbalance (`Enrolled` is the minority class) means macro-F1 is a more honest metric than raw accuracy; per-class recall for `Enrolled` is worth checking specifically.
- This is a correlational model, not causal — a feature being "important" (e.g., debtor status) does not mean forcing a change in it would change the outcome.
- The "early_warning" feature set still includes 1st-semester grades, so it's an early-*mid-year* warning, not a true day-one prediction. A stricter version could use enrollment-only features for a "before classes even start" model.

## Project Structure

```
student-dropout-predictor/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/                  # (not committed — see .gitignore)
│   └── processed/            # cleaned dataset saved here by preprocessing.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_leakage_and_cleaning.ipynb
│   └── 03_modeling.ipynb
├── src/
│   ├── preprocessing.py      # load, clean, flag leakage, define feature sets
│   ├── features.py           # engineered feature helpers
│   ├── train.py              # trains + compares 3 models x 2 feature sets
│   └── evaluate.py           # feature importance + error analysis
├── models/                   # (optional — save trained models here)
└── reports/
    ├── metrics.csv
    ├── metrics_pivot.csv
    ├── feature_importance.png
    ├── misclassified_examples.csv
    └── confusion_matrices/
```

## How to Run

```bash
pip install -r requirements.txt

# 1. Clean data and inspect leakage columns
python src/preprocessing.py

# 2. Train and compare all models on both feature sets
python src/train.py

# 3. Feature importance + error analysis on the best model
python src/evaluate.py
```

## Tech Stack

Python, pandas, scikit-learn, XGBoost, matplotlib/seaborn, `ucimlrepo`
