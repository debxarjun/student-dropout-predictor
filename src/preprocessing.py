"""
preprocessing.py

Data loading, cleaning, and leakage analysis for the
Student Dropout & Academic Success project.

Dataset: UCI ML Repo #697 "Predict Students' Dropout and Academic Success"
4,424 students, 36 features, 3-class target (Dropout / Enrolled / Graduate).
"""
import pandas as pd
from ucimlrepo import fetch_ucirepo


def load_data() -> pd.DataFrame:
    """Fetch the UCI dataset and return features + target as one dataframe."""
    dataset = fetch_ucirepo(id=697)
    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()
    df = pd.concat([X, y], axis=1)
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """
    The UCI version is already deduplicated/cleaned by the original
    researchers, but we still verify — never trust a 'no missing values'
    claim blindly.
    """
    print("Shape:", df.shape)
    missing = df.isnull().sum()
    print("\nMissing values per column:\n", missing[missing > 0] if missing.sum() else "None")
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nTarget distribution:\n", df["Target"].value_counts(normalize=True))

    df = df.drop_duplicates().reset_index(drop=True)
    return df


def flag_leakage_features(df: pd.DataFrame) -> list:
    """
    LEAKAGE CHECK:
    This dataset mixes features known at ENROLLMENT TIME with features
    known only at the END of semester 1 and semester 2 (e.g.
    'Curricular units 2nd sem (grade)', 'Curricular units 2nd sem (approved)').

    If your use case is "predict dropout risk EARLY so we can intervene",
    then 2nd-semester outcome features are leakage — by the time you know
    them, the semester is basically over and the 'prediction' is far less
    useful for early intervention. Some of these features are near-
    deterministic proxies for the target itself (e.g. a student with 0
    evaluations in 2nd-sem curricular units is very likely a dropout).

    We flag these explicitly rather than silently including them, so the
    reader can decide which framing (early-warning vs end-of-year
    postmortem) they actually want, and so we can measure exactly how
    much they inflate reported performance.
    """
    leakage_candidates = [c for c in df.columns if "2nd sem" in c]
    print(f"\nFlagged {len(leakage_candidates)} potential leakage columns:")
    for c in leakage_candidates:
        print(" -", c)
    return leakage_candidates


def get_feature_sets(df: pd.DataFrame):
    """
    Returns two feature sets so both experiments can be run and compared:

    - 'early'  : only enrollment-time + 1st semester features
                 (realistic early-warning use case)
    - 'full'   : everything, including 2nd semester outcomes
                 (upper bound / shows how much the leakage inflates
                 performance)
    """
    leakage_cols = flag_leakage_features(df)
    early_features = [c for c in df.columns if c not in leakage_cols + ["Target"]]
    full_features = [c for c in df.columns if c != "Target"]
    return early_features, full_features, leakage_cols


if __name__ == "__main__":
    df = load_data()
    df = basic_cleaning(df)
    early_feats, full_feats, leakage_cols = get_feature_sets(df)

    df.to_csv("data/processed/students_clean.csv", index=False)

    print(f"\nEarly-warning feature set: {len(early_feats)} features")
    print(f"Full feature set: {len(full_feats)} features")
    print("\nSaved cleaned data to data/processed/students_clean.csv")
