r"""serve_diabetes_abdellah.py - Phase 5 custom model API.

A FastAPI service that loads Abdellah Boudlal's trained diabetes
classification model and exposes health and prediction endpoints.

Author: Abdellah Boudlal
Date: 2026-08

Educational Use Only:
    This project demonstrates machine learning model serving.
    It is not a medical diagnostic tool and must not replace
    professional medical advice, testing, or treatment.

Process:
    - Load the saved model bundle from artifacts/.
    - Validate incoming health-indicator values.
    - Return a binary classification and model probability.
    - Provide a health endpoint to confirm service availability.

Model Artifact:
    artifacts/diabetes_model_abdellah.joblib

Run from the repository root:

    uv run fastapi dev src/mlstudio/serve_diabetes_abdellah.py

Interactive API documentation:

    http://127.0.0.1:8000/docs
"""

# === Section 1. IMPORTS ===

import logging
from pathlib import Path
from typing import Any, Final, cast

from datafun_toolkit.logger import get_logger, log_header
from fastapi import FastAPI
import joblib
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier

__all__ = [
    "app",
    "health",
    "predict",
    "predict_from_request",
]

# === Section 2. CONFIGURE LOGGER ===

LOG: logging.Logger = get_logger("M06-CUSTOM-API", level="DEBUG")
log_header(LOG, "M06-CUSTOM-API")

# === Section 3. CONSTANTS AND CONFIGURATION ===

MODEL_PATH: Final[Path] = Path("artifacts") / "diabetes_model_abdellah.joblib"

FEATURE_COLS: Final[list[str]] = [
    "HighBP",
    "HighChol",
    "BMI",
    "Smoker",
    "PhysActivity",
    "GenHlth",
    "Age",
    "Income",
]

# === Section 4. REQUEST MODEL ===


class DiabetesRequest(BaseModel):
    """Input values required by the custom diabetes model."""

    high_bp: int = Field(
        ge=0,
        le=1,
        description="High blood pressure indicator: 0=no, 1=yes.",
    )
    high_chol: int = Field(
        ge=0,
        le=1,
        description="High cholesterol indicator: 0=no, 1=yes.",
    )
    bmi: float = Field(
        gt=0,
        le=100,
        description="Body mass index.",
    )
    smoker: int = Field(
        ge=0,
        le=1,
        description="Smoking-history indicator: 0=no, 1=yes.",
    )
    phys_activity: int = Field(
        ge=0,
        le=1,
        description="Physical activity indicator: 0=no, 1=yes.",
    )
    general_health: int = Field(
        ge=1,
        le=5,
        description="General-health category from 1 to 5.",
    )
    age_group: int = Field(
        ge=1,
        le=13,
        description="Encoded age category from 1 to 13.",
    )
    income_group: int = Field(
        ge=1,
        le=8,
        description="Encoded income category from 1 to 8.",
    )


# === Section 5. LOAD THE MODEL BUNDLE ===

LOG.info(f"Loading custom model from: {MODEL_PATH}")

if not MODEL_PATH.exists():
    LOG.error(f"Custom model file not found: {MODEL_PATH}")
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. "
        "Run 'uv run python -m mlstudio.model_builder_abdellah' first."
    )

model_bundle: dict[str, Any] = joblib.load(MODEL_PATH)

MODEL: RandomForestClassifier = cast(
    RandomForestClassifier,
    model_bundle["model"],
)

SAVED_FEATURE_COLS: list[str] = cast(
    list[str],
    model_bundle["feature_cols"],
)

CLASS_LABELS: dict[int, str] = cast(
    dict[int, str],
    model_bundle["class_labels"],
)

if SAVED_FEATURE_COLS != FEATURE_COLS:
    raise ValueError(
        "The saved model feature columns do not match the API feature columns. "
        f"Saved: {SAVED_FEATURE_COLS}; API: {FEATURE_COLS}"
    )

LOG.info("Custom diabetes model loaded successfully")

# === Section 6. CREATE THE FASTAPI APP ===

app = FastAPI(
    title="Diabetes Risk Classification API - Abdellah Boudlal",
    description=(
        "An educational FastAPI service that demonstrates how to serve "
        "a trained machine learning classification model. "
        "This service does not provide a medical diagnosis."
    ),
    version="1.0.0",
)

# === Section 7. HEALTH ENDPOINT ===


@app.get("/health")
def health() -> dict[str, Any]:
    """Confirm that the custom API and saved model are available."""
    LOG.info("Health endpoint requested")

    return {
        "status": "ok",
        "service": "Diabetes Risk Classification API",
        "author": "Abdellah Boudlal",
        "model_loaded": MODEL is not None,
        "model_path": str(MODEL_PATH),
        "feature_count": len(FEATURE_COLS),
        "features": FEATURE_COLS,
        "educational_use_only": True,
    }


# === Section 8. PURE PREDICTION FUNCTION ===


def predict_from_request(
    model: RandomForestClassifier,
    request: DiabetesRequest,
) -> dict[str, Any]:
    """Convert a validated request into a model prediction."""
    feature_values: list[float] = [
        float(request.high_bp),
        float(request.high_chol),
        float(request.bmi),
        float(request.smoker),
        float(request.phys_activity),
        float(request.general_health),
        float(request.age_group),
        float(request.income_group),
    ]

    predicted_class: int = int(model.predict([feature_values])[0])
    probabilities = model.predict_proba([feature_values])[0]

    positive_probability: float = float(probabilities[1])
    predicted_label: str = CLASS_LABELS.get(
        predicted_class,
        str(predicted_class),
    )

    return {
        "prediction": predicted_class,
        "prediction_label": predicted_label,
        "probability_diabetes_or_prediabetes": round(
            positive_probability,
            4,
        ),
        "educational_use_only": True,
        "disclaimer": (
            "This model output is not a medical diagnosis and must not "
            "replace professional medical advice or testing."
        ),
    }


# === Section 9. PREDICTION ENDPOINT ===


@app.post("/predict")
def predict(request: DiabetesRequest) -> dict[str, Any]:
    """Return a prediction from validated health-indicator inputs."""
    LOG.info("Custom diabetes prediction request received")

    result = predict_from_request(MODEL, request)

    LOG.info(
        "Prediction returned: "
        f"class={result['prediction']}, "
        f"label={result['prediction_label']}"
    )

    return result
