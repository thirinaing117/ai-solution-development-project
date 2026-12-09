"""Decision Tree model: fill missing values, then fit a single decision tree.

Why it is a comparison model (from the EDA):
- The EDA found maintenance jumps at sensor cut-off points. A tree splits on exactly such
  cut-offs ("vibration > x"), so it can model them directly, unlike Logistic Regression.
- Easy to explain: the fitted tree is a set of if/else rules (see get_tree_rules()) and
  shows which sensors matter most (see get_feature_importances()).
- No scaling needed: a split only compares a sensor with a cut-off value.
- A single tree overfits easily (high variance), so max_depth and min_samples_leaf limit
  its size. Comparing it with the Random Forest shows what averaging many trees adds.

Notes: All settings come from config.json -> "models" -> "decision_tree".
Tuning is done by train.py (python src/train.py --tune), the same way as every other model.

Standalone check (cross-validation scores, tuning, feature importances, rules, saves the model):
    python src/models/decisiontree.py
"""

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parent.parent.parent


class DecisionTreeModel:
    """Imputer -> DecisionTreeClassifier, flagged with a custom threshold."""

    name = "Decision Tree"
    CONFIG_KEY = "decision_tree"

    def __init__(self, config):
        section = config["models"][self.CONFIG_KEY]
        self.params = section["params"]
        self.threshold = section.get("threshold", 0.5)
        self.random_state = config["random_state"]
        self.impute_strategy = section.get("impute_strategy", "median")
        self.model_path = ROOT / section["model_path"]
        self.cv_splits = section.get("tuning", {}).get("cv_splits", 5)
        self.pipeline = None

    def build(self):
        """Return the unfitted sklearn Pipeline (also used by tuning in train.py)."""
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy=self.impute_strategy)),
                ("model", DecisionTreeClassifier(**self.params, random_state=self.random_state)),
            ]
        )

    def fit(self, X, y):
        """Train on the training data and return the model itself."""
        self._validate_xy(X, y)
        self.pipeline = self.build().fit(X, y)
        return self

    def predict_proba(self, X):
        """Return the chance of each class per row: [chance of 0, chance of 1].

        The chance is the share of maintenance rows in the leaf the reading falls into.
        """
        self._require_fitted()
        return self.pipeline.predict_proba(X)

    def predict(self, X, threshold=None):
        """Predict 0 or 1 per row: 1 when the chance of maintenance >= threshold."""
        cut = self.threshold if threshold is None else threshold
        return (self.predict_proba(X)[:, 1] >= cut).astype(int)

    def cross_validate_train(self, X, y):
        """Compare training vs. validation scores on the training data, to check for
        overfitting (train much higher than validation) or underfitting (both low).

        Returns:
            Mean train and validation ("cv") scores for accuracy, balanced_accuracy,
            precision, recall and f1.
        """
        self._validate_xy(X, y)
        cv = TimeSeriesSplit(n_splits=self.cv_splits)
        metrics = ("accuracy", "balanced_accuracy", "precision", "recall", "f1")
        estimator = self.pipeline if self.pipeline is not None else self.build()
        results = cross_validate(
            estimator, X, y, cv=cv, scoring=metrics, return_train_score=True, n_jobs=-1
        )
        summary = {}
        for metric in metrics:
            summary[f"train_{metric}"] = float(results[f"train_{metric}"].mean())
            summary[f"cv_{metric}"] = float(results[f"test_{metric}"].mean())
        return summary

    def get_feature_importances(self, feature_names):
        """Return each sensor's importance, most important first.

        Importance is how much the sensor's splits reduce impurity (gini or entropy) over
        the whole tree. The values add up to 1. A sensor the tree never splits on gets 0.
        """
        self._require_fitted()
        importances = self.pipeline.named_steps["model"].feature_importances_
        return pd.Series(importances, index=feature_names).sort_values(ascending=False)

    def get_tree_rules(self, feature_names, max_depth=3):
        """Return the top levels of the tree as readable if/else rules.

        Args:
            feature_names: Column names, in the order the model was trained on.
            max_depth: How many levels to show (deeper levels are cut off).
        """
        self._require_fitted()
        tree = self.pipeline.named_steps["model"]
        return export_text(tree, feature_names=list(feature_names), max_depth=max_depth)

    def save(self, path=None):
        """Save the fitted pipeline to a file (model_path from config.json by default)."""
        self._require_fitted()
        save_path = Path(path) if path is not None else self.model_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as file:
            pickle.dump(self.pipeline, file)
        return save_path

    def load(self, path=None):
        """Load a previously saved pipeline (model_path from config.json by default)."""
        load_path = Path(path) if path is not None else self.model_path
        try:
            with open(load_path, "rb") as file:
                self.pipeline = pickle.load(file)
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Saved model not found: {load_path}") from err
        return self

    def _require_fitted(self):
        """Stop with a clear message if the model is used before fit() or load()."""
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted yet. Call fit() or load() first.")

    @staticmethod
    def _validate_xy(X, y):
        """Check that X and y are not empty and have the same number of rows."""
        if len(X) == 0 or len(y) == 0:
            raise ValueError("Training features and target cannot be empty")
        if len(X) != len(y):
            raise ValueError(f"Mismatched lengths: X has {len(X)} rows, y has {len(y)} rows")


def main():
    """Standalone check on the training data only: CV scores, tuning, importances, rules, save."""
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from pipeline import DEFAULT_CONFIG_PATH, DataPipeline
    from train import tune, with_params

    parser = argparse.ArgumentParser(description="Check, tune and save the Decision Tree.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    args = parser.parse_args()

    data_pipeline = DataPipeline(args.config)
    split = data_pipeline.run()
    config = data_pipeline.config

    print("--- 1. Baseline Decision Tree (time-ordered CV on X_train) ---")
    dt_model = DecisionTreeModel(config)
    for key, val in dt_model.cross_validate_train(split.X_train, split.y_train).items():
        print(f"  {key:<24}: {val:.4f}")

    print("\n--- 2. Tuning Decision Tree ---")
    best_params = tune(DecisionTreeModel, config, split)
    if best_params:
        dt_model = DecisionTreeModel(with_params(config, DecisionTreeModel, best_params))
    dt_model.fit(split.X_train, split.y_train)

    print("--- 3. Tuned Model (time-ordered CV on X_train) ---")
    for key, val in dt_model.cross_validate_train(split.X_train, split.y_train).items():
        print(f"  {key:<24}: {val:.4f}")

    print("\n--- 4. Feature Importances ---")
    print(dt_model.get_feature_importances(data_pipeline.features).round(4))

    print("\n--- 5. Tree Rules (top 3 levels) ---")
    print(dt_model.get_tree_rules(data_pipeline.features, max_depth=3))

    saved_to = dt_model.save()
    print(f"Saved fitted pipeline to: {saved_to}")


if __name__ == "__main__":
    main()
