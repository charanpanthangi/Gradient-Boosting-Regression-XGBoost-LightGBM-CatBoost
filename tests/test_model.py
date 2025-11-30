from app.data import load_data
from app.preprocess import split_data
from app.model import train_models


def test_train_models_small_config():
    X, y = load_data()
    splits = split_data(X, y, test_size=0.1)
    models = train_models(splits, n_estimators=20, max_depth=4)
    assert set(models.keys()) == {"xgboost", "lightgbm", "catboost"}
    for model in models.values():
        preds = model.predict(splits.X_test)
        assert len(preds) == len(splits.X_test)
