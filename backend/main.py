from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).parent / "models" / "early_warning.joblib"
_bundle = None

app = FastAPI(
    title="Student Dropout Predictor API",
    description="Early-warning model using enrollment and first-semester signals.",
    version="1.0.0",
)


class PredictionInput(BaseModel):
    admission_grade: int = Field(ge=0, le=200)
    sem1_enrolled: int = Field(ge=0, le=10)
    sem1_approved: int = Field(ge=0, le=10)
    sem1_grade: float = Field(ge=0, le=20)
    age: int = Field(ge=17, le=60)
    tuition_up_to_date: bool


def get_bundle():
    global _bundle
    if _bundle is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="The early-warning model was not built. Check the Vercel backend build logs.",
            )
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


@app.get("/api/health")
def health():
    try:
        bundle = get_bundle()
    except HTTPException as error:
        return {
            "status": "model_unavailable",
            "model_ready": False,
            "message": error.detail,
        }
    return {
        "status": "ok",
        "model_ready": True,
        "model": "Random Forest · early-warning features",
        "accuracy": bundle["metrics"]["accuracy"],
        "macro_f1": bundle["metrics"]["macro_f1"],
        "training_rows": bundle["metrics"]["training_rows"],
        "classes": bundle["class_names"],
    }


@app.post("/api/predict")
def predict(payload: PredictionInput):
    if payload.sem1_approved > payload.sem1_enrolled:
        raise HTTPException(
            status_code=422,
            detail="Approved units cannot be greater than enrolled units.",
        )

    bundle = get_bundle()
    row = dict(bundle["defaults"])
    row["Admission grade"] = payload.admission_grade
    row["Curricular units 1st sem (enrolled)"] = payload.sem1_enrolled
    row["Curricular units 1st sem (approved)"] = payload.sem1_approved
    row["Curricular units 1st sem (grade)"] = payload.sem1_grade
    row["Age at enrollment"] = payload.age
    row["Tuition fees up to date"] = int(payload.tuition_up_to_date)
    row["sem1_approval_ratio"] = (
        payload.sem1_approved / payload.sem1_enrolled
        if payload.sem1_enrolled > 0
        else 0.0
    )
    row["is_debtor_or_fees_pending"] = int(not payload.tuition_up_to_date)
    row["age_gap_from_typical"] = max(payload.age - 18, 0)

    values = pd.DataFrame(
        [[row[name] for name in bundle["feature_columns"]]],
        columns=bundle["feature_columns"],
    )
    model = bundle["model"]
    encoded_scores = model.predict_proba(values)[0]
    scores = {
        bundle["class_names"][int(class_index)]: float(score)
        for class_index, score in zip(model.classes_, encoded_scores)
    }
    outcome = max(scores, key=scores.get)
    return {
        "outcome": outcome,
        "scores": scores,
        "highest_score": scores[outcome],
        "notice": "This is a screening aid based on one institution's historical data, not a final decision.",
    }
