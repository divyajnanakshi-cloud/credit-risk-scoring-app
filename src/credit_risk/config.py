"""Shared configuration: feature schema, risk thresholds and artifact file names."""

from __future__ import annotations

import os
from pathlib import Path

# Single source of truth for the model's input features (training and app).
REQUIRED_COLS: list[str] = [
    "AGE",
    "INCOME",
    "EMPLOYMENT_STATUS",
    "LOAN_AMOUNT",
    "LOAN_TERM",
    "INTEREST_RATE",
    "NUM_OF_DEPENDENTS",
    "MARITAL_STATUS",
    "EDUCATION_LEVEL",
]
TARGET_COL: str = "CREDIT_SCORE"

# Credit-score cut-offs used to assign risk tiers.
LOW_RISK_MIN_SCORE: float = 750.0
MEDIUM_RISK_MIN_SCORE: float = 650.0

# Artifact file names written by training and read by the web app.
MODEL_FILE = "credit_score_model.pkl"
SCALER_FILE = "scaler.pkl"
ENCODERS_FILE = "encoders.pkl"
MODEL_INFO_FILE = "model_info.pkl"
SHAP_BACKGROUND_FILE = "shap_background_data.pkl"


def default_artifacts_dir() -> Path:
    """Return the artifacts directory (``CREDIT_RISK_ARTIFACTS`` env var or ``./artifacts``)."""
    return Path(os.environ.get("CREDIT_RISK_ARTIFACTS", "artifacts"))
