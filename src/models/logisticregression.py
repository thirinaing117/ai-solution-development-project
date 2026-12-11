"""Logistic Regression model: fill missing values, scale the sensors, then fit a logistic regression.

Why it is a comparison model (from the EDA):
- Simple and explainable: one weight per sensor (see get_feature_coefficients()).
- It is linear, so it fits a smooth line. The EDA found maintenance jumps at cut-off points,
  which trees handle better. LR shows how much that matters.
- Unlike trees, it needs the sensors scaled to the same range (StandardScaler).
- Because it is linear, it gets two extra yes/no columns, temperature > 90 and vibration > 80
  ("cutoff_features" in config.json). Without them it cannot model the sudden jump at those
  values and raises far more false alarms for the same recall.

Notes: All settings come from config.json -> "models" -> "logistic_regression".
Tuning is done by train.py (python src/train.py --tune), the same way as every other model.

Standalone check (cross-validation scores, tuning, coefficients, saves the model):
    python src/models/logisticregression.py
"""

import argparse
import pickle
import sys
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent


def add_cutoff_columns(X, cutoffs):
    """Add a 0/1 column per sensor cut-off, e.g. temperature_above_90 (EDA section 7).

    A linear model cannot learn a sudden jump at 90 °C on its own, so we hand it the jump
    as a yes/no column. A missing temperature counts as "not above" (it is filled with the
    median, 75 °C, in the next step anyway).
    """
    X = X.copy()
    for sensor, limit in cutoffs.items():
        X[f"{sensor}_above_{limit:g}"] = (X[sensor] > limit).astype(int)
    return X


class LogisticRegressionModel:
    """Imputer -> StandardScaler -> LogisticRegression, flagged with a custom threshold."""

    name = "Logistic Regression"
    CONFIG_KEY = "logistic_regression"

    def __init__(self, config):
        section = config["models"][self.CONFIG_KEY]
        self.params = section["params"]
        self.threshold = section.get("threshold", 0.5)
        self.random_state = config["random_state"]
        self.impute_strategy = section.get("impute_strategy", "median")
        self.model_path = ROOT / section["model_path"]
        self.cv_splits = section.get("tuning", {}).get("cv_splits", 5)
        self.cutoffs = section.get("cutoff_features", {})
        self.pipeline = None

    def build(self):
        """Return the unfitted sklearn Pipeline (also used by tuning in train.py)."""
        steps = []
        if self.cutoffs:
            steps.append(
                ("cutoffs", FunctionTransformer(add_cutoff_columns, kw_args={"cutoffs": self.cutoffs}))
            )
        steps += [
            ("impute", SimpleImputer(strategy=self.impute_strategy)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(**self.params, random_state=self.random_state)),
        ]
        return Pipeline(steps)

    def fit(self, X, y):
        """Train on the training data and return the model itself."""
        self._validate_xy(X, y)
        self.pipeline = self.build().fit(X, y)
        return self

    def predict_proba(self, X):
        """Return the chance of each class per row: [chance of 0, chance of 1]."""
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

    def get_feature_coefficients(self, feature_names=None):
        """Return each column's weight, biggest effect first.

        Because the columns are scaled, the weights can be compared directly. A positive
        weight raises the chance of maintenance, a negative one lowers it. The cut-off
        columns (e.g. temperature_above_90) are included, so feature_names is only needed
        for a model saved before they were added.
        """
        self._require_fitted()
        coefs = self.pipeline.named_steps["model"].coef_[0]
        names = getattr(self.pipeline.named_steps["impute"], "feature_names_in_", feature_names)
        return pd.Series(coefs, index=names).sort_values(key=abs, ascending=False)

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
    """Standalone check on the training data only: CV scores, tuning, coefficients, save."""
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from pipeline import DEFAULT_CONFIG_PATH, DataPipeline
    from train import tune, with_params

    parser = argparse.ArgumentParser(description="Check, tune and save the Logistic Regression.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    args = parser.parse_args()

    data_pipeline = DataPipeline(args.config)
    split = data_pipeline.run()
    config = data_pipeline.config

    print("--- 1. Baseline Logistic Regression (time-ordered CV on X_train) ---")
    lr_model = LogisticRegressionModel(config)
    for key, val in lr_model.cross_validate_train(split.X_train, split.y_train).items():
        print(f"  {key:<24}: {val:.4f}")

    print("\n--- 2. Tuning Logistic Regression ---")
    best_params = tune(LogisticRegressionModel, config, split)
    if best_params:
        lr_model = LogisticRegressionModel(with_params(config, LogisticRegressionModel, best_params))
    lr_model.fit(split.X_train, split.y_train)

    print("--- 3. Tuned Model (time-ordered CV on X_train) ---")
    for key, val in lr_model.cross_validate_train(split.X_train, split.y_train).items():
        print(f"  {key:<24}: {val:.4f}")

    print("\n--- 4. Standardized Feature Coefficients ---")
    print(lr_model.get_feature_coefficients(data_pipeline.features).round(4))

    saved_to = lr_model.save()
    print(f"\nSaved fitted pipeline to: {saved_to}")


if __name__ == "__main__":
    main()
