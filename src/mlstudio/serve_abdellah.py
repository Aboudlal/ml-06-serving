r"""serve_abdellah.py - Phase 4 technical modification.

A customized FastAPI service that loads a trained Penguin species
classifier and exposes both /health and /predict endpoints.

Author: Abdellah Boudlal
Date: 2026-08

Technical Modification:
    - Added a GET /health endpoint.
    - Customized the FastAPI application title.
    - The health endpoint confirms that the service is running and
      provides basic information about the loaded model.

Process:
    - Load a saved model from artifacts/.
    - Accept a GET request to verify the health of the API.
    - Accept a POST request with Penguin measurements.
    - Return the predicted Penguin species.

Data Source:
    - artifacts/model.joblib
    - The model is trained by model_builder_case.py or the project notebook.

Terminal commands to run this custom service from the project root folder:

    uv run fastapi dev src/mlstudio/serve_abdellah.py

For production:

    uv run fastapi run src/mlstudio/serve_abdellah.py

Alternative Uvicorn commands:

    uv run uvicorn mlstudio.serve_abdellah:app --reload
    uv run uvicorn mlstudio.serve_abdellah:app

Test the new health endpoint in Windows PowerShell:

    Invoke-RestMethod `
        -Uri "http://127.0.0.1:8000/health" `
        -Method Get |
        ConvertTo-Json

Test the prediction endpoint in Windows PowerShell:

    $body = @{
        bill_length_mm    = 39.1
        bill_depth_mm     = 18.7
        flipper_length_mm = 181
        body_mass_g       = 3750
    } | ConvertTo-Json

    Invoke-RestMethod `
        -Uri "http://127.0.0.1:8000/predict" `
        -Method Post `
        -ContentType "application/json" `
        -Body $body

Interactive FastAPI documentation:

    http://127.0.0.1:8000/docs
"""

# === Section 1. IMPORTS ===

import logging
from pathlib import Path
from typing import Any, Final

from datafun_toolkit.logger import get_logger, log_header
from fastapi import FastAPI, HTTPException
import joblib
from sklearn.ensemble import RandomForestClassifier

__all__ = ["app", "health", "predict_from_features", "predict"]

# === Section 2. CONFIGURE LOGGER ===

LOG: logging.Logger = get_logger("M06", level="DEBUG")
log_header(LOG, "M06")

# === Section 3. CONSTANTS AND CONFIGURATION ===

# The path to the saved model artifact.
MODEL_PATH: Final[Path] = Path("artifacts") / "model.joblib"

# The feature columns the model was trained on.
# These must match exactly what was used during training.
FEATURE_COLS: Final[list[str]] = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]

# === Section 4. LOAD THE MODEL ===

LOG.info(f"Loading model from: {MODEL_PATH}")

if not MODEL_PATH.exists():
    LOG.error(f"Model file not found: {MODEL_PATH}")
    raise FileNotFoundError(
        f"Model not found at {MODEL_PATH}. "
        "Run the training notebook or model_builder_case.py first."
    )

MODEL = joblib.load(MODEL_PATH)
LOG.info("Model loaded successfully")

# === Section 5. CREATE THE APP ===

app = FastAPI(
    title="Penguin Species Classifier - Abdellah Boudlal",
    description=(
        "A customized FastAPI service that checks service health "
        "and predicts Penguin species."
    ),
    version="1.0.0",
)

# === Section 6. DEFINE THE HEALTH ENDPOINT ===


@app.get("/health")
def health() -> dict[str, Any]:
    """Return information confirming that the API and model are available."""
    LOG.info("Health endpoint requested")

    return {
        "status": "ok",
        "service": "Penguin Species Classifier",
        "author": "Abdellah Boudlal",
        "model_loaded": MODEL is not None,
        "model_path": str(MODEL_PATH),
        "feature_count": len(FEATURE_COLS),
        "features": FEATURE_COLS,
    }


# === Section 7. DEFINE THE PREDICTION FUNCTION ===


def predict_from_features(
    model: RandomForestClassifier,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Validate the supplied measurements and return a species prediction."""
    try:
        features = [float(payload[column]) for column in FEATURE_COLS]
    except KeyError as exc:
        raise ValueError(f"Missing required feature: {exc}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid feature value: {exc}") from exc

    label: str = str(model.predict([features])[0])

    return {
        "prediction": label,
    }


# === Section 8. DEFINE THE PREDICT ENDPOINT ===


@app.post("/predict")
def predict(payload: dict[str, Any]) -> dict[str, Any]:
    """Receive Penguin measurements and return the predicted species."""
    LOG.info("Prediction request received")

    try:
        result = predict_from_features(MODEL, payload)
        LOG.info(f"Prediction returned: {result['prediction']}")
        return result
    except ValueError as exc:
        LOG.warning(f"Invalid prediction request: {exc}")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
