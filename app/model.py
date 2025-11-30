"""Model training utilities for gradient boosting regressors."""
from __future__ import annotations

from typing import Dict

import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from .preprocess import DatasetSplits


def train_models(
    splits: DatasetSplits,
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    random_state: int = 42,
) -> Dict[str, object]:
    """
    Train XGBoost, LightGBM, and CatBoost regressors.

    Args:
        splits: DatasetSplits containing training and test data.
        n_estimators: Number of boosting rounds.
        learning_rate: Shrinkage applied after each tree.
        max_depth: Maximum tree depth for XGBoost (controls model complexity).
        random_state: Seed for reproducibility.

    Returns:
        Dictionary mapping model names to fitted model instances.
    """

    # Gradient boosting builds trees sequentially; each tree corrects the
    # mistakes of the previous ensemble, which is why a moderate learning
    # rate with more estimators is common for smooth learning.

    xgb_model = XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=random_state,
        n_jobs=-1,
    )

    lgbm_model = LGBMRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state,
    )

    cat_model = CatBoostRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        depth=max_depth,
        random_seed=random_state,
        verbose=0,
    )

    xgb_model.fit(splits.X_train, splits.y_train)
    lgbm_model.fit(splits.X_train, splits.y_train)
    cat_model.fit(splits.X_train, splits.y_train)

    return {"xgboost": xgb_model, "lightgbm": lgbm_model, "catboost": cat_model}


__all__ = ["train_models"]
