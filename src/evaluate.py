"""
evaluate.py

Post-training analysis: feature importance (which features actually
drive predictions) and a closer look at where the best model fails.
Run this after train.py.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

from preprocessing import load_data, basic_cleaning, get_feature_sets
from features import add_engineered_features

os.makedirs("reports", exist_ok=True)


def plot_feature_importance(model, feature_names, top_n=15, out_path="reports/feature_importance.png"):
    importances = pd.Series(model.feature_importances_, index=feature_names)
    top = importances.sort_values(ascending=False).head(top_n)

    plt.figure(figsize=(8, 6))
    top.sort_values().plot(kind="barh")
    plt.title(f"Top {top_n} Feature Importances (Random Forest, early-warning features)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved feature importance plot to {out_path}")
    print("\nTop features:\n", top.sort_values(ascending=False))
    return top


def error_analysis(model, X_test, y_test, class_names, df_test_full):
    """
    Look specifically at misclassified rows to understand failure modes —
    this is the 'where does the model fail and why' section of the README.
    """
    preds = model.predict(X_test)
    misclassified_mask = preds != y_test

    print(f"\nMisclassified: {misclassified_mask.sum()} / {len(y_test)} "
          f"({misclassified_mask.mean() * 100:.1f}%)")

    errors = df_test_full.loc[X_test.index[misclassified_mask]].copy()
    errors["true_label"] = [class_names[i] for i in y_test[misclassified_mask]]
    errors["predicted_label"] = [class_names[i] for i in preds[misclassified_mask]]

    # Most common confusion pair
    confusion_pairs = errors.groupby(["true_label", "predicted_label"]).size().sort_values(ascending=False)
    print("\nMost common confusion pairs:\n", confusion_pairs.head(5))

    errors.to_csv("reports/misclassified_examples.csv", index=False)
    print("\nSaved misclassified examples to reports/misclassified_examples.csv")
    return errors


if __name__ == "__main__":
    df = load_data()
    df = basic_cleaning(df)
    early_feats, _, _ = get_feature_sets(df)
    df = add_engineered_features(df)
    feature_cols = early_feats + [
        "sem1_approval_ratio", "is_debtor_or_fees_pending", "age_gap_from_typical"
    ]

    X = df[feature_cols]
    y_encoder = LabelEncoder()
    y = y_encoder.fit_transform(df["Target"])
    class_names = y_encoder.classes_

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    plot_feature_importance(model, feature_cols)
    error_analysis(model, X_test, y_test, class_names, df)
