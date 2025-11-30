"""Preprocessing utilities for splitting and preparing data."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class DatasetSplits:
    """Container for train/test splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    scaler: StandardScaler | None = None


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> DatasetSplits:
    """
    Split the dataset into training and test sets.

    Tree-based models do not strictly require feature scaling, but keeping a
    ``StandardScaler`` handy allows quick experimentation or downstream use with
    linear models.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return DatasetSplits(X_train, X_test, y_train, y_test)


def optional_scale_features(
    splits: DatasetSplits, use_scaling: bool = False
) -> DatasetSplits:
    """
    Optionally scale features using ``StandardScaler``.

    Args:
        splits: DatasetSplits object produced by :func:`split_data`.
        use_scaling: Whether to apply scaling.

    Returns:
        Updated DatasetSplits with scaled ``X_train`` and ``X_test`` if requested.
    """

    if not use_scaling:
        return splits

    scaler = StandardScaler()
    splits.X_train = pd.DataFrame(
        scaler.fit_transform(splits.X_train),
        columns=splits.X_train.columns,
        index=splits.X_train.index,
    )
    splits.X_test = pd.DataFrame(
        scaler.transform(splits.X_test),
        columns=splits.X_test.columns,
        index=splits.X_test.index,
    )
    splits.scaler = scaler
    return splits


__all__ = ["DatasetSplits", "split_data", "optional_scale_features"]
