"""Flask web app: upload applicants, get credit score, risk tier and SHAP explanation.

Run:
    python -m credit_risk.webapp.app            # uses ./artifacts
    CREDIT_RISK_ARTIFACTS=path/to/artifacts python -m credit_risk.webapp.app
"""

from __future__ import annotations

import os
import re
import secrets
import uuid
from datetime import timedelta
from pathlib import Path

import pandas as pd
from flask import Flask, redirect, render_template, request, session, url_for
from markupsafe import Markup, escape

from ..advice import generate_personalized_advice
from ..config import default_artifacts_dir
from ..features import encode_for_inference, missing_columns
from ..registry import ModelBundle, load_bundle
from ..risk import classify_risk

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def bold_markdown(text: str) -> Markup:
    """Escape ``text`` and render ``**bold**`` spans as <strong> (used by templates)."""
    return Markup(re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", str(escape(text))))


def read_upload(file) -> pd.DataFrame:
    """Read an uploaded CSV or Excel file into a DataFrame."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{suffix}'. Upload .csv or .xlsx.")
    return pd.read_csv(file) if suffix == ".csv" else pd.read_excel(file)


def create_app(artifacts_dir: str | Path | None = None,
               bundle: ModelBundle | None = None) -> Flask:
    """Application factory. Loads the model bundle and SHAP explainer once at startup."""
    from ..explain import build_explainer, explain, save_waterfall

    app = Flask(__name__)
    app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    app.permanent_session_lifetime = timedelta(minutes=30)
    app.jinja_env.filters["bold"] = bold_markdown

    shap_dir = Path(app.static_folder) / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    bundle = bundle or load_bundle(artifacts_dir or default_artifacts_dir())
    explainer = build_explainer(bundle.model, bundle.background)
    feature_names = bundle.feature_names
    app.logger.info("Loaded %s with SHAP explainer.", bundle.model_name)

    demo_user = os.environ.get("DEMO_USERNAME", "admin")
    demo_password = os.environ.get("DEMO_PASSWORD", "admin")

    @app.route("/")
    def home():
        return render_template("homepage.html")

    @app.route("/login", methods=["POST"])
    def login():
        if (request.form.get("username") == demo_user
                and secrets.compare_digest(request.form.get("password", ""), demo_password)):
            return redirect(url_for("creditscore"))
        return render_template("homepage.html", error="Invalid credentials."), 401

    @app.route("/signup", methods=["POST"])
    def signup():
        # Demo only: accounts are not stored.
        return redirect(url_for("creditscore"))

    @app.route("/creditscore")
    def creditscore():
        return render_template("creditscore.html", required_cols=feature_names)

    @app.route("/predict", methods=["POST"])
    def predict():
        file = request.files.get("file")
        if file is None or not file.filename:
            return render_template("creditscore.html", required_cols=feature_names,
                                   error="No file uploaded."), 400
        try:
            df = read_upload(file)
        except Exception as exc:  # noqa: BLE001 - surface parse errors to the user
            return render_template("creditscore.html", required_cols=feature_names,
                                   error=str(exc)), 400

        missing = missing_columns(df, feature_names)
        if missing:
            return render_template("creditscore.html", required_cols=feature_names,
                                   error=f"Missing columns: {missing}"), 400

        X = encode_for_inference(df, bundle.encoders, feature_names)
        X_scaled = pd.DataFrame(bundle.scaler.transform(X), columns=feature_names)
        preds = bundle.model.predict(X_scaled.values)
        explanation = explain(explainer, X_scaled)

        clear_plots()
        results = []
        for i, pred in enumerate(preds):
            assessment = classify_risk(pred)
            plot_name = f"shap_{uuid.uuid4().hex}.png"
            save_waterfall(explanation[i], shap_dir / plot_name)
            summary = generate_personalized_advice(
                feature_names, explanation[i].values,
                df.iloc[i][feature_names].tolist(), assessment.risk)
            results.append({
                "row": i + 1,
                "score": assessment.score,
                "risk": assessment.risk,
                "decision": assessment.decision,
                "plot": plot_name,
                "summary_text": summary,
            })

        session.permanent = True
        session["prediction_result"] = results
        return redirect(url_for("analysis"))

    @app.route("/analysis")
    def analysis():
        return render_template("analysis.html", results=session.get("prediction_result"))

    @app.route("/budget")
    def budget():
        return render_template("budget.html")

    def clear_plots() -> None:
        """Delete SHAP plots generated for the current session's previous upload."""
        for entry in session.get("prediction_result") or []:
            name = Path(entry.get("plot", "")).name
            if name:
                (shap_dir / name).unlink(missing_ok=True)

    @app.route("/clear_session")
    def clear_session():
        clear_plots()
        session.pop("prediction_result", None)
        return redirect(url_for("creditscore"))

    return app


def main() -> None:
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    create_app().run(host=os.environ.get("HOST", "127.0.0.1"),
                     port=int(os.environ.get("PORT", "5000")), debug=debug)


if __name__ == "__main__":
    main()
