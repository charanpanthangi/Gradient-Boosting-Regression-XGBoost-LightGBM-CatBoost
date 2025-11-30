import numpy as np

from app.data import load_data
from app.evaluate import evaluate_models
from app.model import train_models
from app.preprocess import split_data


def test_evaluate_models_returns_metrics():
    X, y = load_data()
    splits = split_data(X, y, test_size=0.1)
    models = train_models(splits, n_estimators=10)
    results = evaluate_models(models, splits.X_test, splits.y_test)

    assert set(results.keys()) == {"xgboost", "lightgbm", "catboost"}
    for metrics in results.values():
        assert {"mse", "mae", "rmse", "r2"}.issubset(metrics.keys())
        assert metrics["mse"] >= 0
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= 0
        assert metrics["r2"] <= 1
