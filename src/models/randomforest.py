from sklearn.ensemble import RandomForestClassifier  # the forest of decision trees
from sklearn.impute import SimpleImputer  # fills missing temperatures
from sklearn.pipeline import Pipeline  # chains the steps so they always run in order


class RandomForestModel:
    """Median imputer -> RandomForestClassifier, flagged with a custom threshold."""

    name = "Random Forest"  # shown in printouts and the comparison table
    CONFIG_KEY = "random_forest"  # where its settings live in config.json

    def __init__(self, config):
        section = config["models"][self.CONFIG_KEY]  # this model's part of config.json
        self.params = section["params"]  # forest settings, e.g. n_estimators, max_depth
        self.threshold = section.get("threshold", 0.5)  # train.py picks this from the validation check
        self.random_state = config["random_state"]  # same random trees every run
        self.pipeline = None  # empty until fit() is called

    def build(self):
        """Return the unfitted sklearn Pipeline (also used by tuning in train.py)."""
        return Pipeline(
            [
                # Step 1: fill missing temperatures with the training median.
                ("impute", SimpleImputer(strategy="median")),
                # Step 2: the forest. n_jobs=-1 uses every CPU core to build trees in parallel.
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
        self.pipeline = self.build().fit(X, y)  # learns the median, then grows the trees
        return self  # lets you write model.fit(...).predict(...)

    def predict(self, X, threshold=None):
        """Predict 0 or 1 per row: 1 when the share of trees voting "maintenance" >= threshold."""
        cut = self.threshold if threshold is None else threshold  # a given threshold overrides the default
        chance = self.pipeline.predict_proba(X)[:, 1]  # column 1 = chance of "maintenance"
        return (chance >= cut).astype(int)  # True/False -> 1/0
