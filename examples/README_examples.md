# Examples

Use these snippets to quickly run parts of the pipeline in a Python shell or script.

```python
from app.data import load_data
from app.preprocess import split_data
from app.model import train_models
from app.evaluate import evaluate_models

X, y = load_data()
splits = split_data(X, y)
models = train_models(splits, n_estimators=100)  # smaller for a quick test
results = evaluate_models(models, splits.X_test, splits.y_test)
print(results)
```
