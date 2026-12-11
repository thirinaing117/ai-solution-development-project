import pickle  # saves the fitted model to a file and loads it back
from pathlib import Path  # file paths that work on Windows and Linux

from sklearn.ensemble import RandomForestClassifier  # the forest of decision trees
from sklearn.impute import SimpleImputer  # fills missing temperatures
from sklearn.pipeline import Pipeline  # chains the steps so they always run in order

ROOT = Path(__file__).resolve().parent.parent.parent  # the project folder


class RandomForestModel:
    """Median imputer -> RandomForestClassifier, flagged with a custom threshold."""

    name = "Random Forest"  # shown in printouts and the comparison table
    CONFIG_KEY = "random_forest"  # where its settings live in config.json

    def __init__(self, config):
        section = config["models"][self.CONFIG_KEY]  # this model's part of config.json
        self.params = section["params"]  # forest settings, e.g. n_estimators, max_depth
        self.threshold = section.get("threshold", 0.5)  # train.py picks this from the validation check
        self.random_state = config["random_state"]  # same random trees every run
        self.model_path = ROOT / section.get("model_path", "saved_model/random_forest.pkl")  # where save() writes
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
        """Predict 0 or 1 per row: 1 when the chance of "maintenance" >= threshold.

        The chance is the average over all trees of the (class-weighted) share of maintenance
        rows in the leaf the reading lands in. It ranks readings well, but because of
        class_weight="balanced" it is not a true probability (it runs higher than the real rate).
        """
        cut = self.threshold if threshold is None else threshold  # a given threshold overrides the default
        chance = self.pipeline.predict_proba(X)[:, 1]  # column 1 = chance of "maintenance"
        return (chance >= cut).astype(int)  # True/False -> 1/0

    def save(self, path=None):
        """Save the fitted pipeline to a file (model_path from config.json by default)."""
        if self.pipeline is None:  # nothing to save before fit()
            raise RuntimeError("Model is not fitted yet. Call fit() first.")
        save_path = Path(path) if path is not None else self.model_path
        save_path.parent.mkdir(parents=True, exist_ok=True)  # create saved_model/ if needed
        with open(save_path, "wb") as file:
            pickle.dump(self.pipeline, file)  # the imputer and all trees in one file
        return save_path  # train.py prints where it went

    def load(self, path=None):
        """Load a previously saved pipeline (model_path from config.json by default)."""
        load_path = Path(path) if path is not None else self.model_path
        try:
            with open(load_path, "rb") as file:
                self.pipeline = pickle.load(file)  # ready to predict, no training needed
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Saved model not found: {load_path}") from err
        return self
