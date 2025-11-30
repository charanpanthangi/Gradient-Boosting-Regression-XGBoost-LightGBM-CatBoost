"""Data loading utilities for the California Housing dataset."""
from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_california_housing() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load the California Housing dataset from scikit-learn.

    Returns:
        Tuple containing the feature DataFrame ``X`` and target Series ``y``.
    """

    dataset = fetch_california_housing(as_frame=True)
    X = dataset.data
    y = dataset.target
    return X, y


def load_data() -> Tuple[pd.DataFrame, pd.Series]:
    """
    Wrapper function to load the dataset.

    Keeping a simple alias makes it easy to extend this module later if you want
    to support multiple datasets.
    """

    return load_california_housing()


__all__ = ["load_california_housing", "load_data"]
