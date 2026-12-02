"""Fast end-to-end check: train on tiny synthetic data, save/load, score via the Flask app."""
import io

import pytest
from sklearn.ensemble import RandomForestRegressor

from credit_risk.registry import load_bundle, save_bundle
from credit_risk.synthetic import make_synthetic
from credit_risk.train import train_and_select

pytest.importorskip("shap")
pytest.importorskip("flask")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    result = train_and_select(
        make_synthetic(120), n_seeds=2, verbose=False,
        models={"RandomForest": lambda s: RandomForestRegressor(n_estimators=10, random_state=s)})
    out = tmp_path_factory.mktemp("artifacts")
    save_bundle(result.bundle, out)
    return out


def test_bundle_roundtrip(artifacts):
    b = load_bundle(artifacts)
    assert b.model_name == "RandomForest" and len(b.feature_names) == 9


def test_app_predicts_and_renders(artifacts):
    from credit_risk.webapp.app import create_app

    app = create_app(artifacts)
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/budget").status_code == 200
    csv = make_synthetic(3, seed=5, with_target=False).to_csv(index=False).encode()
    resp = client.post("/predict", data={"file": (io.BytesIO(csv), "a.csv")},
                       content_type="multipart/form-data")
    assert resp.status_code == 302
    page = client.get("/analysis").get_data(as_text=True)
    assert page.count("Applicant ") == 3 and "Risk" in page
    assert client.get("/clear_session").status_code == 302
    bad = make_synthetic(1, with_target=False).drop(columns=["AGE"]).to_csv(index=False).encode()
    resp = client.post("/predict", data={"file": (io.BytesIO(bad), "b.csv")},
                       content_type="multipart/form-data")
    assert resp.status_code == 400
