"""Feature engineering: categorical encoding and feature selection."""

from __future__ import annotations

from typing import Iterable, Mapping

import pandas as pd
from sklearn.preprocessing import LabelEncoder

from .config import REQUIRED_COLS

UNKNOWN_CATEGORY = -1


def missing_columns(df: pd.DataFrame, required: Iterable[str] = REQUIRED_COLS) -> list[str]:
    """Return the required columns that are absent from ``df`` (in schema order)."""
    return [c for c in required if c not in df.columns]


def fit_label_encoders(
    df: pd.DataFrame, keep: Iterable[str] = REQUIRED_COLS
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Label-encode every text column of ``df``.

    Returns the encoded copy and the fitted encoders for the columns listed in
    ``keep`` (the ones the model actually uses and the app must reproduce).
    """
    encoded = df.copy()
    keep = set(keep)
    encoders: dict[str, LabelEncoder] = {}
    for col in encoded.select_dtypes(include=["object", "string"]).columns:
        le = LabelEncoder()
        encoded[col] = le.fit_transform(encoded[col].astype(str))
        if col in keep:
            encoders[col] = le
    return encoded, encoders


def encode_for_inference(
    df: pd.DataFrame,
    encoders: Mapping[str, LabelEncoder],
    feature_names: Iterable[str] = REQUIRED_COLS,
) -> pd.DataFrame:
    """Encode new data with the encoders learned at training time.

    Categories never seen during training map to ``UNKNOWN_CATEGORY`` (-1).
    Text columns without a saved encoder fall back to pandas category codes.
    Returns only ``feature_names`` in model order.
    """
    feature_names = list(feature_names)
    missing = missing_columns(df, feature_names)
    if missing:
        raise KeyError(f"Missing columns: {missing}")

    processed = df.copy()
    for col in processed.select_dtypes(include=["object", "string"]).columns:
        if col in encoders:
            le = encoders[col]
            known = {str(c): i for i, c in enumerate(le.classes_)}
            processed[col] = processed[col].map(lambda x: known.get(str(x), UNKNOWN_CATEGORY))
        else:
            processed[col] = processed[col].astype("category").cat.codes
    return processed[feature_names]
