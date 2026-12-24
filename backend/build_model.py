"""Build the compact early-warning model during the Vercel backend build."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from ucimlrepo import fetch_ucirepo

TARGET = "Target"
OUTPUT = Path(__file__).parent / "models" / "early_warning.joblib"


def main():
    dataset = fetch_ucirepo(id=697)
    frame = pd.concat(
        [dataset.data.features.copy(), dataset.data.targets.copy()],
        axis=1,
    ).drop_duplicates().reset_index(drop=True)

    frame["sem1_approval_ratio"] = (
        frame["Curricular units 1st sem (approved)"]
        / frame["Curricular units 1st sem (enrolled)"].replace(0, pd.NA)
    ).fillna(0).astype(float)
    frame["is_debtor_or_fees_pending"] = (
        (frame["Debtor"] == 1) | (frame["Tuition fees up to date"] == 0)
    ).astype(int)
    frame["age_gap_from_typical"] = (
        frame["Age at enrollment"] - 18
    ).clip(lower=0)

    # Exclude all second-semester outcomes to preserve the project's
    # early-warning framing and avoid target leakage.
    engineered_columns = {
        "sem1_approval_ratio",
        "is_debtor_or_fees_pending",
        "age_gap_from_typical",
    }
    feature_columns = [
        name for name in frame.columns
        if name != TARGET
        and "2nd sem" not in name
        and name not in engineered_columns
    ] + [
        "sem1_approval_ratio",
        "is_debtor_or_fees_pending",
        "age_gap_from_typical",
    ]

    x = frame[feature_columns].apply(pd.to_numeric, errors="raise")
    encoder = LabelEncoder()
    y = encoder.fit_transform(frame[TARGET].astype(str))
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model = RandomForestClassifier(
        n_estimators=140,
        max_depth=18,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "class_names": encoder.classes_.tolist(),
        # The UI exposes six fields. Other early-warning features use the
        # training split's median, matching the existing Streamlit demo.
        "defaults": x_train.median(numeric_only=True).to_dict(),
        "metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
            "training_rows": int(len(x_train)),
        },
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, OUTPUT, compress=3)
    print(
        "Built early-warning model:",
        OUTPUT,
        "accuracy=",
        round(bundle["metrics"]["accuracy"], 4),
        "macro_f1=",
        round(bundle["metrics"]["macro_f1"], 4),
    )


if __name__ == "__main__":
    main()
