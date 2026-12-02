"""Save and load the trained model bundle (model, scaler, encoders, SHAP background)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import (
    ENCODERS_FILE,
    MODEL_FILE,
    MODEL_INFO_FILE,
    SCALER_FILE,
    SHAP_BACKGROUND_FILE,
)


@dataclass
class ModelBundle:
    """Everything the app needs to score and explain new applicants."""

    model: Any
    scaler: Any
    encoders: dict
    model_name: str
    feature_names: list[str]
    background: pd.DataFrame


def _dump(obj: Any, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _load(path: Path) -> Any:
    # Only load pickles you created yourself: unpickling runs arbitrary code.
    with open(path, "rb") as f:
        return pickle.load(f)


def save_bundle(bundle: ModelBundle, artifacts_dir: str | Path) -> Path:
    """Write the bundle as separate pickle files into ``artifacts_dir``."""
    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    _dump(bundle.model, out / MODEL_FILE)
    _dump(bundle.scaler, out / SCALER_FILE)
    _dump(bundle.encoders, out / ENCODERS_FILE)
    _dump({"model_name": bundle.model_name, "feature_names": bundle.feature_names},
          out / MODEL_INFO_FILE)
    bundle.background.to_pickle(out / SHAP_BACKGROUND_FILE)
    return out


def load_bundle(artifacts_dir: str | Path) -> ModelBundle:
    """Load a bundle written by :func:`save_bundle` (or by the original training script)."""
    src = Path(artifacts_dir)
    missing = [f for f in (MODEL_FILE, SCALER_FILE, ENCODERS_FILE, MODEL_INFO_FILE,
                           SHAP_BACKGROUND_FILE) if not (src / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts in '{src}': {missing}. "
            "Run `python -m credit_risk.train --data <file>` first.")
    info = _load(src / MODEL_INFO_FILE)
    return ModelBundle(
        model=_load(src / MODEL_FILE),
        scaler=_load(src / SCALER_FILE),
        encoders=_load(src / ENCODERS_FILE),
        model_name=info["model_name"],
        feature_names=list(info["feature_names"]),
        background=pd.read_pickle(src / SHAP_BACKGROUND_FILE),
    )
