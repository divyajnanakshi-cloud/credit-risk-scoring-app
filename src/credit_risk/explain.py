"""SHAP explainability helpers (global plots after training, waterfall per applicant)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before importing pyplot
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402


def build_explainer(model: Any, background: pd.DataFrame, n_background: int = 100) -> Any:
    """Create a SHAP explainer using a sample of the scaled training data as background."""
    sample = shap.sample(background, min(n_background, len(background)), random_state=0)
    return shap.Explainer(model, sample)


def explain(explainer: Any, X_scaled: pd.DataFrame) -> Any:
    """Compute SHAP values (additivity check off: tree/MLP explainers can drift slightly)."""
    return explainer(X_scaled, check_additivity=False)


def save_waterfall(row_explanation: Any, path: str | Path, dpi: int = 100) -> None:
    """Save a SHAP waterfall plot for a single prediction."""
    shap.plots.waterfall(row_explanation, show=False)
    plt.savefig(path, bbox_inches="tight", dpi=dpi)
    plt.close("all")


def save_global_plots(shap_values: Any, X: pd.DataFrame, model_name: str,
                      out_dir: str | Path, dpi: int = 150) -> list[Path]:
    """Save global importance (bar), beeswarm summary and one sample waterfall plot."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "shap_global_importance.png", out / "shap_summary_plot.png",
             out / "shap_local_explanation_sample.png"]

    plt.figure()
    shap.summary_plot(shap_values, X, plot_type="bar", show=False)
    plt.title(f"Global Feature Importance ({model_name})")
    plt.tight_layout()
    plt.savefig(paths[0], dpi=dpi)
    plt.close("all")

    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.title(f"Detailed SHAP Summary ({model_name})")
    plt.tight_layout()
    plt.savefig(paths[1], dpi=dpi)
    plt.close("all")

    plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.title("SHAP Waterfall Plot for One Prediction (Sample)")
    plt.tight_layout()
    plt.savefig(paths[2], dpi=dpi)
    plt.close("all")
    return paths
