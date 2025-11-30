# Gradient Boosting Regression: XGBoost vs LightGBM vs CatBoost

A beginner-friendly, end-to-end template that trains and compares three leading
boosted tree regressors on the scikit-learn California Housing dataset.

## What is Gradient Boosting?

Gradient Boosting builds many shallow decision trees **sequentially**. Each new
tree focuses on the mistakes of the previous ensemble, gradually reducing
errors. Compared to a single decision tree, boosting typically offers:

- Better bias/variance balance (smaller trees but many of them)
- Strong performance on tabular datasets with mixed feature scales
- Built-in handling of non-linear relationships and feature interactions

## Model Overview: XGBoost vs LightGBM vs CatBoost

| Model | Strengths | Considerations |
| --- | --- | --- |
| **XGBoost** | Mature ecosystem, strong defaults, good CPU/GPU support | Slightly heavier to train than LightGBM in some cases |
| **LightGBM** | Very fast with large/high-dimensional data thanks to histogram-based splits | Can be sensitive to categorical handling unless encoded |
| **CatBoost** | Excellent with categorical data out-of-the-box, robust defaults | Training can be slower but often needs less tuning |

## Dataset

- **California Housing** from scikit-learn (`fetch_california_housing`).
- Predicts median house value using features like latitude, longitude,
income, and average rooms.

## Pipeline

1. **Load data** (`app/data.py`).
2. **Split (and optionally scale) data** (`app/preprocess.py`).
3. **Train models** (`app/model.py`): `XGBRegressor`, `LGBMRegressor`, `CatBoostRegressor`.
4. **Evaluate** (`app/evaluate.py`): MSE, MAE, RMSE, R².
5. **Visualize** (`app/visualize.py`): feature importances, predicted vs actual.
6. **Run script** (`app/main.py`) or the provided notebook.

## How to Run

### Local (Python)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app/main.py
```

### Docker

```bash
docker build -t boosting-regression .
docker run --rm boosting-regression
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/demo_gradient_boosting_regression.ipynb
```

## Example Output (console)

```
Loading data…
Splitting data…
Training models (XGBoost, LightGBM, CatBoost)…
Evaluating models…
xgboost    | MSE: 0.25xx | MAE: 0.30xx | RMSE: 0.50xx | R2: 0.8x
lightgbm   | MSE: 0.26xx | MAE: 0.31xx | RMSE: 0.51xx | R2: 0.8x
catboost   | MSE: 0.24xx | MAE: 0.29xx | RMSE: 0.49xx | R2: 0.8x
Saved metrics to artifacts/metrics.csv
```

## Project Structure

```
app/
├── data.py          # Load California Housing dataset
├── preprocess.py    # Split + optional scaling
├── model.py         # Train XGBoost, LightGBM, CatBoost
├── evaluate.py      # Metrics (MSE, MAE, RMSE, R²)
├── visualize.py     # Feature importance + predicted vs actual plots
└── main.py          # Orchestrates the full workflow
notebooks/
└── demo_gradient_boosting_regression.ipynb
examples/
└── README_examples.md
```

## Future Improvements

- Hyperparameter tuning (GridSearch, Optuna).
- Early stopping for faster, robust training.
- GPU training when available.
- SHAP-based explainability to visualize local feature effects.

## License

MIT License. See [LICENSE](LICENSE).
