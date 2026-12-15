"""Save and load the model together with its decision threshold.

The model and the threshold are one file, so the evaluate stage and the API always
apply the same decision rule. This module must not import training dependencies,
because the serving image does not install them.
"""
from pathlib import Path
from typing import NamedTuple

import joblib


class ModelBundle(NamedTuple):
    model: object
    threshold: float

    def predict(self, X):
        """Return the fraud probabilities and the 0/1 labels of the rows in X.

        A claim counts as fraud when its probability is greater than or equal to the threshold.
        """
        proba = self.model.predict_proba(X)[:, 1]
        return proba, (proba >= self.threshold).astype(int)


def save_bundle(path, model, threshold: float) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Store a plain dict, so that the file does not depend on the ModelBundle class.
    joblib.dump({"model": model, "threshold": float(threshold)}, path)


def load_bundle(path) -> ModelBundle:
    data = joblib.load(path)
    if not isinstance(data, dict) or not {"model", "threshold"} <= data.keys():
        raise ValueError(f"{path} does not contain a model and a threshold. Run the train stage again.")
    return ModelBundle(data["model"], data["threshold"])
