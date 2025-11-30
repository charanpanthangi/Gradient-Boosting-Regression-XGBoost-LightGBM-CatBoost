"""Visualization helpers for model comparison."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


sns.set(style="whitegrid")


def _ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def plot_feature_importance(
    models: Dict[str, object], feature_names: Iterable[str], output_dir: str = "artifacts"
) -> List[Path]:
    """
    Create feature importance bar plots for each model and save as SVG files.
    """

    output_paths: List[Path] = []
    _ensure_dir(output_dir)

    for name, model in models.items():
        # Different libraries expose importances slightly differently.
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "get_feature_importance"):
            importances = model.get_feature_importance()
        else:
            continue

        importance_df = pd.DataFrame(
            {"feature": list(feature_names), "importance": importances}
        ).sort_values("importance", ascending=False)

        plt.figure(figsize=(8, 5))
        sns.barplot(x="importance", y="feature", data=importance_df)
        plt.title(f"Feature Importance - {name}")
        plt.tight_layout()
        path = Path(output_dir) / f"feature_importance_{name}.svg"
        plt.savefig(path, format="svg")
        plt.close()
        output_paths.append(path)

    return output_paths


def plot_predictions(
    y_true: pd.Series,
    predictions: Dict[str, pd.Series],
    output_dir: str = "artifacts",
) -> List[Path]:
    """
    Plot predicted vs. actual values for each model.
    """

    output_paths: List[Path] = []
    _ensure_dir(output_dir)

    for name, preds in predictions.items():
        plt.figure(figsize=(6, 6))
        sns.scatterplot(x=y_true, y=preds, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], "r--")
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title(f"Predicted vs Actual - {name}")
        plt.tight_layout()
        path = Path(output_dir) / f"pred_vs_actual_{name}.svg"
        plt.savefig(path, format="svg")
        plt.close()
        output_paths.append(path)

    return output_paths


__all__ = ["plot_feature_importance", "plot_predictions"]
