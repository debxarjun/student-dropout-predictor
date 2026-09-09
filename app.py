"""
app.py

Streamlit demo for the Student Dropout Predictor.
Run locally with: streamlit run app/app.py
Deploy for free at: https://share.streamlit.io

This app trains the model fresh on startup (cached) rather than loading a
pickled model file, so the demo always reflects the current src/ code and
there's no large binary model file to commit to the repo.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from preprocessing import load_data, basic_cleaning, get_feature_sets
from features import add_engineered_features

st.set_page_config(page_title="Student Dropout Predictor", page_icon="🎓", layout="wide")


@st.cache_resource(show_spinner="Training model (first load only, cached after)...")
def get_trained_model():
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

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="macro")
    cm = confusion_matrix(y_test, preds)

    return model, feature_cols, class_names, df, acc, f1, cm


model, feature_cols, class_names, df, acc, f1, cm = get_trained_model()

st.title("🎓 Student Dropout Predictor")
st.caption(
    "Predicts Dropout / Enrolled / Graduate using only enrollment-time and "
    "1st-semester data — deliberately excluding 2nd-semester outcomes to "
    "avoid data leakage. See the [GitHub repo](https://github.com/debxarjun/student-dropout-predictor) "
    "for the full leakage analysis and model comparison."
)

col1, col2, col3 = st.columns(3)
col1.metric("Model", "Random Forest")
col2.metric("Accuracy (test set)", f"{acc:.1%}")
col3.metric("Macro F1 (test set)", f"{f1:.3f}")

st.divider()

tab1, tab2 = st.tabs(["🔮 Try a Prediction", "📊 Model Performance"])

with tab1:
    st.subheader("Enter student details")
    st.info(
        "Only a few key features are exposed here for a fast demo. All other "
        "features are filled with the dataset median so predictions are "
        "based mainly on what you change below.",
        icon="ℹ️",
    )

    default_row = df[feature_cols].median(numeric_only=True)

    left, right = st.columns(2)
    with left:
        admission_grade = st.slider("Admission grade", 0, 200, 120)
        sem1_enrolled = st.slider("1st sem units enrolled", 0, 10, 6)
        sem1_approved = st.slider("1st sem units approved", 0, 10, 5)
    with right:
        sem1_grade = st.slider("1st sem average grade", 0, 20, 12)
        age = st.slider("Age at enrollment", 17, 60, 19)
        tuition_ok = st.selectbox("Tuition fees up to date?", ["Yes", "No"])

    if st.button("Predict Outcome", type="primary"):
        row = default_row.copy()
        row["Admission grade"] = admission_grade
        row["Curricular units 1st sem (enrolled)"] = sem1_enrolled
        row["Curricular units 1st sem (approved)"] = sem1_approved
        row["Curricular units 1st sem (grade)"] = sem1_grade
        row["Age at enrollment"] = age
        row["Tuition fees up to date"] = 1 if tuition_ok == "Yes" else 0
        row["sem1_approval_ratio"] = sem1_approved / sem1_enrolled if sem1_enrolled > 0 else 0
        row["age_gap_from_typical"] = max(age - 18, 0)
        row["is_debtor_or_fees_pending"] = 0 if tuition_ok == "Yes" else 1

        input_df = pd.DataFrame([row])[feature_cols]
        pred = model.predict(input_df)[0]
        proba = model.predict_proba(input_df)[0]

        st.success(f"**Predicted outcome: {class_names[pred]}**")
        proba_df = pd.DataFrame({"Outcome": class_names, "Probability": proba}).sort_values(
            "Probability", ascending=False
        )
        st.bar_chart(proba_df.set_index("Outcome"))

with tab2:
    st.subheader("Confusion Matrix (Random Forest, early-warning features)")
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    st.subheader("Key Finding")
    st.markdown(
        """
        Including 2nd-semester outcome data (data leakage for an early-warning
        use case) raises accuracy from **75.0% → 78.6%** and macro-F1 from
        **0.655 → 0.707**. This app deliberately uses only the honest,
        deployable **early-warning** model — see the
        [full writeup](https://github.com/debxarjun/student-dropout-predictor#models-compared)
        for the complete comparison.
        """
    )
