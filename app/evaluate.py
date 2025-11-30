"""Evaluation utilities for regression models."""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


Metrics = Dict[str, Dict[str, float]]


def evaluate_models(
    models: Dict[str, object], X_test: pd.DataFrame, y_test: pd.Series
) -> Metrics:
    """
    Evaluate regression models using common metrics.

    Returns:
        Dictionary where keys are model names and values are metric dictionaries.
    """

    results: Metrics = {}
    for name, model in models.items():
        preds = model.predict(X_test)
        mse = mean_squared_error(y_test, preds)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_test, preds)
        results[name] = {"mse": mse, "mae": mae, "rmse": rmse, "r2": r2}
    return results


def format_results_table(results: Metrics) -> str:
    """Return a nicely formatted comparison table for console output."""

    rows = []
    for name, metrics in results.items():
        rows.append(
            f"{name:<10} | MSE: {metrics['mse']:.4f} | MAE: {metrics['mae']:.4f} | "
            f"RMSE: {metrics['rmse']:.4f} | R2: {metrics['r2']:.4f}"
        )
    return "\n".join(rows)


__all__ = ["evaluate_models", "format_results_table", "Metrics"]
