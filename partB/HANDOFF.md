# Part B final models for Part C

Use the predictions in this archive for confusion matrices and reporting.
`results.csv` contains one row per scenario and model. `predictions.npz`
contains official test row IDs, labels, and predictions in matching order.

```python
import numpy as np

with np.load("predictions.npz", allow_pickle=False) as data:
    row_ids = data["open_row_id"]
    y_true = data["open_y_true"]
    y_pred = data["open_RandomForest"]
```

Use the prefixes `closed` and `open`, with model keys `kNN`, `RandomForest`,
and `SVM`. Open-world label −1 means unmonitored traffic. TPR counts
monitored traces assigned to their exact site. FPR counts unmonitored
traces assigned to any monitored site.

For inference, use the library versions in `run.json` and the 50 columns
in the order stored in `final_config.json`. The k-NN and SVM models apply
their own saved scaling. Load model files from the trusted team archive.

```python
import json
import joblib

with open("final_config.json") as stream:
    config = json.load(stream)
model = joblib.load("models/open_RandomForest.joblib")
# X_original has the original 758-column Part A feature layout.
predictions = model.predict(X_original[:, config["feature_indices"]])
```

`manifest.json` records each packaged file's byte count and SHA-256.
The final scores use the official test split, which was previously inspected
during development. The final model settings were selected using training
CV and frozen before generating the bundled predictions.
