"""Command-line entry point for training and comparing gradient boosting models."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import load_data
from .evaluate import evaluate_models, format_results_table
from .model import train_models
from .preprocess import optional_scale_features, split_data
from .visualize import plot_feature_importance, plot_predictions


def run(use_scaling: bool = False, output_dir: str = "artifacts") -> None:
    """Run the end-to-end workflow: load, preprocess, train, evaluate, visualize."""

    print("Loading data…")
    X, y = load_data()

    print("Splitting data…")
    splits = split_data(X, y)
    splits = optional_scale_features(splits, use_scaling=use_scaling)

    print("Training models (XGBoost, LightGBM, CatBoost)…")
    models = train_models(splits)

    print("Evaluating models…")
    results = evaluate_models(models, splits.X_test, splits.y_test)
    print(format_results_table(results))

    print("Generating visualizations…")
    preds = {name: model.predict(splits.X_test) for name, model in models.items()}
    plot_predictions(splits.y_test, preds, output_dir=output_dir)
    plot_feature_importance(models, splits.X_train.columns, output_dir=output_dir)

    Path(output_dir).mkdir(exist_ok=True, parents=True)
    metrics_path = Path(output_dir) / "metrics.csv"
    pd.DataFrame(results).T.to_csv(metrics_path)
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":  # pragma: no cover
    run()
