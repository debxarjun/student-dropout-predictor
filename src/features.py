"""
features.py

Small, explicit feature engineering helpers. Kept separate from
preprocessing.py so the "clean the raw data" step and the
"engineer features for modeling" step are independently testable
and easy to reason about.
"""
import pandas as pd


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds a handful of interpretable derived features on top of the raw
    UCI columns. These are intentionally simple and explainable —
    the point of this project is transparent tabular ML, not black-box
    feature bloat.
    """
    df = df.copy()

    # Approval ratio for 1st semester units (0 if 0 units enrolled, to
    # avoid divide-by-zero for edge cases).
    df["sem1_approval_ratio"] = (
        df["Curricular units 1st sem (approved)"]
        / df["Curricular units 1st sem (enrolled)"].replace(0, pd.NA)
    ).fillna(0).astype(float)

    # Whether the student is behind on tuition — a known strong signal
    # in education dropout literature.
    df["is_debtor_or_fees_pending"] = (
        (df["Debtor"] == 1) | (df["Tuition fees up to date"] == 0)
    ).astype(int)

    # Age gap from typical enrollment age (~18-19), as a proxy for
    # "non-traditional student" status, which correlates with dropout risk.
    df["age_gap_from_typical"] = (df["Age at enrollment"] - 18).clip(lower=0)

    return df


def add_engineered_features_full(df: pd.DataFrame) -> pd.DataFrame:
    """
    Same as add_engineered_features, plus a 2nd-semester equivalent ratio.
    Only use this on the 'full_with_leakage' feature set — keeping it
    separate makes it impossible to accidentally leak this into the
    early-warning experiment.
    """
    df = add_engineered_features(df)
    df["sem2_approval_ratio"] = (
        df["Curricular units 2nd sem (approved)"]
        / df["Curricular units 2nd sem (enrolled)"].replace(0, pd.NA)
    ).fillna(0).astype(float)
    return df
