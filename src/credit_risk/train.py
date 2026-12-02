"""Train and compare credit-score regressors, save the best one and its SHAP plots.

Usage:
    python -m credit_risk.train --data data/credit_score_training_data.xlsx
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Callable

import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .config import REQUIRED_COLS, TARGET_COL, default_artifacts_dir
from .features import fit_label_encoders, missing_columns
from .registry import ModelBundle, save_bundle

MODEL_FACTORIES: dict[str, Callable[[int], object]] = {
    "RandomForest": lambda seed: RandomForestRegressor(random_state=seed),
    "GradientBoosting": lambda seed: GradientBoostingRegressor(random_state=seed),
    "MLPRegressor": lambda seed: MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=500,
                                              random_state=seed),
}


@dataclass
class TrainResult:
    """Best model found during the comparison and its held-out metrics."""

    bundle: ModelBundle
    seed: int
    r2: float
    rmse: float
    mae: float
    X_test_scaled: pd.DataFrame
    comparison: pd.DataFrame


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read the training table from .xlsx/.xls or .csv."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_excel(path)


def train_and_select(df: pd.DataFrame, n_seeds: int = 20, test_size: float = 0.2,
                     models: dict[str, Callable[[int], object]] | None = None,
                     verbose: bool = True) -> TrainResult:
    """Train every model over ``n_seeds`` random train/test splits and keep the best R².

    Each seed controls both the split and the model's random state, as in the
    original experiment.
    """
    models = models or MODEL_FACTORIES
    missing = missing_columns(df, [*REQUIRED_COLS, TARGET_COL])
    if missing:
        raise KeyError(f"Required columns missing from dataset: {missing}")

    encoded, encoders = fit_label_encoders(df)
    X, y = encoded[REQUIRED_COLS], encoded[TARGET_COL]

    best: TrainResult | None = None
    for name, factory in models.items():
        if verbose:
            print(f"\nTraining model: {name}")
        for seed in range(1, n_seeds + 1):
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=seed)
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)

            model = factory(seed)
            model.fit(X_train_s, y_train)
            y_pred = model.predict(X_test_s)

            r2 = r2_score(y_test, y_pred)
            rmse = sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            if verbose:
                print(f"Seed {seed:2d} | R2: {r2:.4f} | RMSE: {rmse:.2f} | MAE: {mae:.2f}")

            if best is None or r2 > best.r2:
                best = TrainResult(
                    bundle=ModelBundle(
                        model=model, scaler=scaler, encoders=encoders, model_name=name,
                        feature_names=list(REQUIRED_COLS),
                        background=pd.DataFrame(X_train_s, columns=REQUIRED_COLS)),
                    seed=seed, r2=r2, rmse=rmse, mae=mae,
                    X_test_scaled=pd.DataFrame(X_test_s, columns=REQUIRED_COLS),
                    comparison=pd.DataFrame({"Actual": y_test.values,
                                             "Predicted": y_pred.round(2)}),
                )
    assert best is not None
    return best


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="Training data (.xlsx or .csv)")
    parser.add_argument("--artifacts", default=str(default_artifacts_dir()),
                        help="Where to save the model bundle (default: ./artifacts)")
    parser.add_argument("--plots", default="outputs/shap",
                        help="Where to save global SHAP plots")
    parser.add_argument("--seeds", type=int, default=20, help="Random splits per model")
    parser.add_argument("--no-plots", action="store_true", help="Skip SHAP plots")
    args = parser.parse_args(argv)

    result = train_and_select(load_dataset(args.data), n_seeds=args.seeds)
    save_bundle(result.bundle, args.artifacts)

    print(f"\nBest model: {result.bundle.model_name} (seed {result.seed})")
    print(f"R2: {result.r2:.4f} | RMSE: {result.rmse:.2f} | MAE: {result.mae:.2f}")
    print(f"Artifacts saved to: {args.artifacts}")
    print("\nSample predictions:")
    print(result.comparison.head(10))

    if not args.no_plots:
        from .explain import build_explainer, explain, save_global_plots

        explainer = build_explainer(result.bundle.model, result.bundle.background)
        shap_values = explain(explainer, result.X_test_scaled)
        paths = save_global_plots(shap_values, result.X_test_scaled,
                                  result.bundle.model_name, args.plots)
        print("SHAP plots saved:", *map(str, paths), sep="\n  ")


if __name__ == "__main__":
    main()
