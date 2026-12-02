import pandas as pd
import pytest

from credit_risk.config import REQUIRED_COLS
from credit_risk.features import (UNKNOWN_CATEGORY, encode_for_inference,
                                  fit_label_encoders, missing_columns)
from credit_risk.synthetic import make_synthetic


def test_missing_columns_reports_in_schema_order():
    df = make_synthetic(3).drop(columns=["INCOME", "AGE"])
    assert missing_columns(df) == ["AGE", "INCOME"]
    assert missing_columns(make_synthetic(3)) == []


def test_fit_label_encoders_encodes_text_and_keeps_required_only():
    df = make_synthetic(20)
    df["NOTES"] = "x"  # text column not used by the model
    encoded, encoders = fit_label_encoders(df)
    assert set(encoders) == {"EMPLOYMENT_STATUS", "MARITAL_STATUS", "EDUCATION_LEVEL"}
    assert "NOTES" not in encoders
    assert encoded.select_dtypes(include="object").empty
    assert df["EMPLOYMENT_STATUS"].dtype == object  # input not mutated


def test_encode_for_inference_roundtrip_and_unknown_category():
    train = make_synthetic(50)
    _, encoders = fit_label_encoders(train)
    new = make_synthetic(4, seed=1, with_target=False)
    new.loc[0, "EMPLOYMENT_STATUS"] = "Astronaut"
    X = encode_for_inference(new, encoders)
    assert list(X.columns) == REQUIRED_COLS
    assert X.loc[0, "EMPLOYMENT_STATUS"] == UNKNOWN_CATEGORY
    le = encoders["MARITAL_STATUS"]
    assert X.loc[1, "MARITAL_STATUS"] == le.transform([new.loc[1, "MARITAL_STATUS"]])[0]


def test_encode_for_inference_drops_extra_columns_and_requires_schema():
    _, encoders = fit_label_encoders(make_synthetic(10))
    new = make_synthetic(2, with_target=False).assign(EXTRA=1)
    assert "EXTRA" not in encode_for_inference(new, encoders).columns
    with pytest.raises(KeyError):
        encode_for_inference(new.drop(columns=["AGE"]), encoders)
