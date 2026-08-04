"""
FastAPI service that serves the trained HAR classifier.

Run locally:
    uvicorn api.main:app --reload

Then POST a 561-length feature vector (matching the UCI HAR feature schema)
to /predict, or try /docs for interactive API docs.
"""

from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

app = FastAPI(
    title="Human Activity Recognition API",
    description="Classifies human activity (walking, sitting, standing, etc.) "
    "from smartphone accelerometer/gyroscope features, trained on the UCI HAR Dataset.",
    version="1.0.0",
)

_model = None
_feature_names = None


def get_model():
    global _model, _feature_names
    if _model is None:
        model_path = MODELS_DIR / "best_model.joblib"
        if not model_path.exists():
            raise RuntimeError(
                "No trained model found. Run `python -m src.train` first to train and save a model."
            )
        _model = joblib.load(model_path)
        _feature_names = joblib.load(MODELS_DIR / "feature_names.joblib")
    return _model, _feature_names


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        description="561 pre-extracted sensor features, in UCI HAR Dataset feature order.",
        min_length=561,
        max_length=561,
    )


class PredictionResponse(BaseModel):
    activity: str
    confidence: float
    probabilities: dict[str, float]


@app.get("/")
def root():
    return {"status": "ok", "message": "HAR API is running. See /docs for usage."}


@app.get("/health")
def health():
    try:
        get_model()
        return {"status": "healthy", "model_loaded": True}
    except RuntimeError as e:
        return {"status": "unhealthy", "model_loaded": False, "detail": str(e)}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    try:
        model, feature_names = get_model()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    import pandas as pd

    X = pd.DataFrame([request.features], columns=feature_names)

    prediction = model.predict(X)[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        probabilities = dict(zip(model.classes_, proba.tolist()))
        confidence = max(proba)
    else:
        probabilities = {prediction: 1.0}
        confidence = 1.0

    return PredictionResponse(
        activity=prediction,
        confidence=confidence,
        probabilities=probabilities,
    )
