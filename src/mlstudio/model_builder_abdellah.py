"""model_builder_abdellah.py - Phase 5 custom project.

Train and save a binary classification model that estimates whether a
survey respondent belongs to the diabetes/prediabetes class.

Author: Abdellah Boudlal
Date: 2026-08

This project is for educational purposes only. It is not a medical
diagnostic tool and should not replace professional medical advice.

Process:
    - Load data/raw/diabetes.csv.
    - Select eight health and demographic features.
    - Split the data into stratified training and testing sets.
    - Train a RandomForestClassifier.
    - Evaluate accuracy, precision, recall, and F1 score.
    - Save the trained model and supporting artifacts.

Run from the repository root with:

    uv run python -m mlstudio.model_builder_abdellah
"""

# === Section 1. IMPORTS ===

import json
import logging
from pathlib import Path
from typing import Final

from datafun_toolkit.logger import get_logger, log_header
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# === Section 2. CONFIGURE LOGGER ===

LOG: logging.Logger = get_logger("M06-CUSTOM", level="DEBUG")
log_header(LOG, "M06-CUSTOM")

# === Section 3. CONSTANTS AND CONFIGURATION ===

DATA_PATH: Final[Path] = Path("data") / "raw" / "diabetes.csv"
TARGET_COL: Final[str] = "Diabetes_binary"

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

TEST_SIZE: Final[float] = 0.20
RANDOM_STATE: Final[int] = 42

MODEL_PATH: Final[Path] = Path("artifacts") / "diabetes_model_abdellah.joblib"

METRICS_PATH: Final[Path] = Path("artifacts") / "diabetes_metrics_abdellah.json"

IMPORTANCE_PATH: Final[Path] = (
    Path("artifacts") / "diabetes_feature_importance_abdellah.csv"
)

# === Section 4. LOAD AND PREPARE DATA ===


def load_data() -> pd.DataFrame:
    """Load the diabetes dataset and prepare the modeling view."""
    LOG.info(f"Loading dataset from: {DATA_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. "
            "Confirm diabetes.csv exists in data/raw."
        )

    df: pd.DataFrame = pd.read_csv(DATA_PATH)

    LOG.info(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    LOG.info(f"Target distribution:\n{df[TARGET_COL].value_counts()}")

    required_columns: list[str] = [TARGET_COL, *FEATURE_COLS]
    missing_columns: list[str] = [
        column for column in required_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    df_model: pd.DataFrame = df[required_columns].dropna().copy()
    df_model[TARGET_COL] = df_model[TARGET_COL].astype(int)

    LOG.info(
        "Model rows after selecting required columns "
        f"and removing missing values: {len(df_model)}"
    )

    return df_model


# === Section 5. SPLIT DATA ===


def split_data(
    df_model: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create reproducible stratified training and testing sets."""
    X: pd.DataFrame = df_model[FEATURE_COLS]
    y: pd.Series = df_model[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    LOG.info(f"Training instances: {len(X_train)}")
    LOG.info(f"Testing instances: {len(X_test)}")

    return X_train, X_test, y_train, y_test


# === Section 6. TRAIN MODEL ===


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """Train the custom diabetes classification model."""
    LOG.info(f"Training RandomForestClassifier on {len(X_train)} instances")

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    LOG.info("Training complete")
    return model


# === Section 7. EVALUATE MODEL ===


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, object]:
    """Evaluate the classifier on held-out test data."""
    predictions = model.predict(X_test)

    metrics: dict[str, object] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
        ).tolist(),
        "training_features": FEATURE_COLS,
        "target": TARGET_COL,
    }

    LOG.info(f"Accuracy:  {metrics['accuracy']:.3f}")
    LOG.info(f"Precision: {metrics['precision']:.3f}")
    LOG.info(f"Recall:    {metrics['recall']:.3f}")
    LOG.info(f"F1 score:  {metrics['f1_score']:.3f}")
    LOG.info(f"Confusion matrix: {metrics['confusion_matrix']}")

    return metrics


# === Section 8. SAVE ARTIFACTS ===


def save_artifacts(
    model: RandomForestClassifier,
    metrics: dict[str, object],
) -> None:
    """Save the model, metrics, and feature importance results."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_bundle: dict[str, object] = {
        "model": model,
        "feature_cols": FEATURE_COLS,
        "target_col": TARGET_COL,
        "class_labels": {
            0: "No diabetes",
            1: "Diabetes or prediabetes",
        },
    }

    joblib.dump(model_bundle, MODEL_PATH)

    with METRICS_PATH.open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=4)

    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "importance": model.feature_importances_,
        }
    ).sort_values(
        by="importance",
        ascending=False,
    )

    importance_df.to_csv(IMPORTANCE_PATH, index=False)

    LOG.info(f"Saved model to: {MODEL_PATH}")
    LOG.info(f"Saved metrics to: {METRICS_PATH}")
    LOG.info(f"Saved feature importance to: {IMPORTANCE_PATH}")
    LOG.info(f"Feature importance:\n{importance_df}")


# === Section 9. SUMMARY ===


def summarize() -> None:
    """Log a summary of the custom project."""
    LOG.info("========================")
    LOG.info("CUSTOM PROJECT SUMMARY")
    LOG.info("========================")
    LOG.info(f"Dataset:  {DATA_PATH}")
    LOG.info(f"Target:   {TARGET_COL}")
    LOG.info(f"Features: {FEATURE_COLS}")
    LOG.info(f"Model:    {MODEL_PATH}")
    LOG.info("========================")


# === MAIN ===


def main() -> None:
    """Run the complete custom model-building workflow."""
    LOG.info("Load data.................")
    df_model = load_data()

    LOG.info("Split data................")
    X_train, X_test, y_train, y_test = split_data(df_model)

    LOG.info("Train model...............")
    model = train_model(X_train, y_train)

    LOG.info("Evaluate model............")
    metrics = evaluate_model(model, X_test, y_test)

    LOG.info("Save artifacts............")
    save_artifacts(model, metrics)

    LOG.info("Summarize.................")
    summarize()

    LOG.info("========================")
    LOG.info("Executed successfully!")
    LOG.info("========================")


if __name__ == "__main__":
    main()
