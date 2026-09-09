"""
train.py

Trains three models on BOTH feature sets (early-warning vs full/leaky)
so we can quantify exactly how much the 2nd-semester features inflate
performance. This comparison is the core finding of the project —
see reports/metrics.csv and the README for the writeup.
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import load_data, basic_cleaning, get_feature_sets
from features import add_engineered_features, add_engineered_features_full

os.makedirs("reports/confusion_matrices", exist_ok=True)
os.makedirs("models", exist_ok=True)


def run_experiment(df: pd.DataFrame, feature_cols: list, label: str, results: list) -> list:
    X = df[feature_cols]
    y_encoder = LabelEncoder()
    y = y_encoder.fit_transform(df["Target"])
    class_names = y_encoder.classes_

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, multi_class="multinomial"),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=42),
    }

    for name, model in models.items():
        if name == "LogisticRegression":
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1_macro = f1_score(y_test, preds, average="macro")

        results.append({
            "feature_set": label,
            "model": name,
            "accuracy": round(acc, 4),
            "f1_macro": round(f1_macro, 4),
        })

        print(f"\n[{label}] {name} — accuracy={acc:.3f}, f1_macro={f1_macro:.3f}")
        print(classification_report(y_test, preds, target_names=class_names))

        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(5, 4))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names,
        )
        plt.title(f"{name} ({label} features)")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.savefig(f"reports/confusion_matrices/{label}_{name}.png")
        plt.close()

    return results


if __name__ == "__main__":
    df = load_data()
    df = basic_cleaning(df)
    early_feats, full_feats, leakage_cols = get_feature_sets(df)

    # Early-warning experiment: enrollment + 1st semester only
    df_early = add_engineered_features(df)
    early_feats_final = early_feats + [
        "sem1_approval_ratio", "is_debtor_or_fees_pending", "age_gap_from_typical"
    ]

    # Full experiment: everything, including 2nd semester outcomes
    df_full = add_engineered_features_full(df)
    full_feats_final = full_feats + [
        "sem1_approval_ratio", "is_debtor_or_fees_pending",
        "age_gap_from_typical", "sem2_approval_ratio"
    ]

    results = []
    results = run_experiment(df_early, early_feats_final, "early_warning", results)
    results = run_experiment(df_full, full_feats_final, "full_with_leakage", results)

    results_df = pd.DataFrame(results)
    results_df.to_csv("reports/metrics.csv", index=False)

    print("\n\n=== FINAL COMPARISON (early_warning vs full_with_leakage) ===")
    pivot = results_df.pivot(index="model", columns="feature_set", values=["accuracy", "f1_macro"])
    print(pivot)
    pivot.to_csv("reports/metrics_pivot.csv")
    print("\nSaved: reports/metrics.csv, reports/metrics_pivot.csv, reports/confusion_matrices/*.png")
