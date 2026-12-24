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

| Feature set | Model | Accuracy | F1 (macro) |
|---|---|---|---|
| early_warning | Logistic Regression | 0.731 | 0.610 |
| early_warning | **Random Forest** | **0.750** | **0.655** |
| early_warning | XGBoost | 0.723 | 0.648 |
| full_with_leakage | Logistic Regression | 0.768 | 0.678 |
| full_with_leakage | **Random Forest** | **0.786** | **0.707** |
| full_with_leakage | XGBoost | 0.768 | 0.707 |

**Random Forest is the best model in both settings** and is the one I'd take forward.

**Key finding — the leakage gap is real but modest, which is itself informative.**
Including 2nd-semester outcome data raises Random Forest's accuracy from
**75.0% → 78.6%** and macro-F1 from **0.655 → 0.707** (~3.6 and ~5.2 points
respectively). That's a genuine, measurable inflation from leakage — but it's
not a huge one, which means the `early_warning` model isn't a weak model
propped up by leaked signal elsewhere; **it's a real early-warning model that
does meaningful work using only information available partway through the
first semester.** The `full_with_leakage` numbers are the ones a less careful
project would report as "the" result — I'm reporting `early_warning` as the
honest, deployable number and using the gap itself as the more interesting
finding.

**The `Enrolled` class is the hardest by a wide margin** in every model —
recall is only **0.28** (Random Forest, early-warning) and **0.36**
(Random Forest, full-leakage), versus 0.76–0.94 recall for `Dropout` and
`Graduate`. This makes sense structurally: `Enrolled` isn't a clean terminal
outcome like the other two classes — it means the student's normal course
duration ended but they're neither graduated nor dropped out, so by
definition their features look "in-between" rather than pointing clearly one
way.

## Confusion Matrices

See `reports/confusion_matrices/*.png` — one per model per feature set.

![Confusion Matrix](reports/confusion_matrices/early_warning_RandomForest.png)

The confusion matrix confirms the pattern above: nearly all of the model's
errors involve the `Enrolled` class being confused with the other two,
rather than `Dropout` and `Graduate` being confused with each other (which
would be a more worrying failure mode, since those are the two classes with
the clearest real-world distinction).

## Feature Importance & Error Analysis

Random Forest feature importances on the early-warning feature set
(`reports/feature_importance.png`):

| Feature | Importance |
|---|---|
| `sem1_approval_ratio` (engineered) | 0.138 |
| Curricular units 1st sem (approved) | 0.101 |
| Curricular units 1st sem (grade) | 0.091 |
| Admission grade | 0.053 |
| Previous qualification (grade) | 0.044 |
| Curricular units 1st sem (evaluations) | 0.043 |
| Course | 0.040 |
| `age_gap_from_typical` (engineered) | 0.038 |
| Father's occupation | 0.037 |
| Age at enrollment | 0.036 |

**The single most important feature is `sem1_approval_ratio`** — an
engineered feature (approved units ÷ enrolled units for semester 1) — which
outperforms every one of the 30 raw columns individually, including the raw
grade and approved-unit-count features it was derived from. This is the
clearest evidence in the project that the feature engineering step added
real signal rather than just convenience.

**Error analysis** (`reports/misclassified_examples.csv`, 221/885 = 25.0%
misclassified overall): the most common confusion pairs are
`Enrolled → Graduate` (66 cases) and `Enrolled → Dropout` (48 cases),
followed by `Dropout → Graduate` (41) and `Dropout → Enrolled` (28). Nearly
all of the model's confusion involves the `Enrolled` class in either
direction — the model is essentially trying to guess which way a
still-enrolled student is trending, which is a genuinely harder and more
ambiguous problem than separating clear graduates from clear dropouts.

## Limitations

- Dataset is from a single Portuguese institution — findings may not generalize to other countries' education systems, grading conventions, or academic calendars.
- Class imbalance (`Enrolled` is only 17.9% of students) directly explains the model's weakest recall — macro-F1 is reported alongside accuracy for this reason, since accuracy alone would hide how poorly the minority class is served.
- This is a correlational model, not causal — a feature being "important" (e.g., father's occupation, admission grade) does not mean intervening on it would change a student's outcome. These should be read as risk indicators, not intervention targets.
- The "early_warning" feature set still includes 1st-semester grades, so this is an early-*mid-year* warning, not a true day-one prediction. A stricter version restricted to enrollment-only features (before classes even start) would likely score lower but would enable earlier intervention — a natural next experiment.
- The leakage gap (3.6 accuracy points / 5.2 F1 points for Random Forest) is specific to this dataset and feature set; it shouldn't be read as a universal rule of thumb for how much leakage "typically" inflates results.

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



## Deploy the web app to Vercel

The repository now contains a Vercel-ready two-service app: a responsive web interface in frontend and a FastAPI prediction endpoint in backend. Import the repository at its root. The root Vercel configuration routes /api requests to FastAPI and the remaining requests to the Vite frontend.

During the backend build, Vercel fetches UCI dataset 697 and trains a compact Random Forest using only enrollment and first-semester features. The built model is bundled with the API, so normal predictions do not download the dataset or retrain on a user's request. The existing Streamlit demo and research notebooks remain available.

The web app needs no API key or database. Configure no environment variables. The build requires access to the UCI dataset source. After import, check the Vercel build logs for the model-build step; the app displays an API status if the model is unavailable.

For local development, install the backend packages from backend/requirements.txt, run python backend/build_model.py once, start the API with uvicorn main:app --reload from the backend folder, and run npm install then npm run dev from frontend. The frontend's local development server forwards /api requests to localhost:8000.

The prediction endpoint returns the model's three class scores: Dropout, Enrolled, and Graduate. The UI also explains that this is a screening demo based on one Portuguese institution's historical dataset. It is not a diagnosis or a basis for automated student decisions.
