"""
Notes: All settings come from config.json -> "models" -> "random_forest".
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


class RandomForestModel:
    """Median imputer -> RandomForestClassifier, flagged with a custom threshold."""

    name = "Random Forest"
    CONFIG_KEY = "random_forest"

    def __init__(self, config):
        section = config["models"][self.CONFIG_KEY]
        self.params = section["params"]
        self.threshold = section.get("threshold", 0.5)
        self.random_state = config["random_state"]
        self.pipeline = None

    def build(self):
        """Return the unfitted sklearn Pipeline (also used by tuning in train.py)."""
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        **self.params, random_state=self.random_state, n_jobs=-1
                    ),
                ),
            ]
        )

    def fit(self, X, y):
        """Train on the training data and return the model itself."""
        self.pipeline = self.build().fit(X, y)
        return self

    def predict(self, X, threshold=None):
        """Predict 0 or 1 per row: 1 when the share of trees voting "maintenance" >= threshold."""
        cut = self.threshold if threshold is None else threshold
        return (self.pipeline.predict_proba(X)[:, 1] >= cut).astype(int)
