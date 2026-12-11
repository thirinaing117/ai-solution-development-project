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
    # X comes from src/pipeline.py (split.X_train or split.X_test), passed in via train.py or main().
    # cutoffs comes from config.json -> "models" -> "logistic_regression" -> "cutoff_features".

    X = X.copy()  # copy so we never mutate the caller's DataFrame in place
    for sensor, limit in cutoffs.items():
        # Creates e.g. "temperature_above_90" and "vibration_above_80" (:g drops trailing .0).
        # Note: (NaN > 90) evaluates to False -> 0, which matches the 75 °C median filled next,
        # "temperature_missing" (added in src/pipeline.py -> clean()) tracks missing-temp risk.
        X[f"{sensor}_above_{limit:g}"] = (X[sensor] > limit).astype(int)
    return X

class LogisticRegressionModel:
    """Imputer -> StandardScaler -> LogisticRegression, flagged with a custom threshold."""

    name = "Logistic Regression"
    CONFIG_KEY = "logistic_regression"

    def __init__(self, config):
        section = config["models"][self.CONFIG_KEY]  # pulls config.json -> "models" -> "logistic_regression"

        # Default hyperparams from config.json (e.g. C=0.01, class_weight="balanced", solver="lbfgs");
        # may be replaced by train.py -> with_params() when running with --tune.
        self.params = section["params"]

        # Decision cutoff for predicting class 1 (defaults to 0.5);
        self.threshold = section.get("threshold", 0.5)

        # Shared seed from top-level config.json -> "random_state" (42) so all models are reproducible.
        self.random_state = config["random_state"]

        # Imputation method from config.json -> "models" -> "logistic_regression" -> "impute_strategy" ("median").
        self.impute_strategy = section.get("impute_strategy", "median")

        # Save location built from ROOT + config.json -> "model_path" ("saved_model/logistic_regression.pkl").
        self.model_path = ROOT / section["model_path"]

        # Number of chronological CV folds from config.json -> "tuning" -> "cv_splits" (5).
        self.cv_splits = section.get("tuning", {}).get("cv_splits", 5)

        # Sensor thresholds from config.json -> "cutoff_features" ({"temperature": 90, "vibration": 80}).
        self.cutoffs = section.get("cutoff_features", {})

        # Holds the fitted sklearn Pipeline after fit() or load().
        # NOTE: src/train.py -> threshold_check() accesses model.pipeline.predict_proba(X_val) directly.
        self.pipeline = None

    def build(self):
        """Return the unfitted sklearn Pipeline (also used by tuning in train.py)."""
        steps = []
        # Step 1 (optional): run add_cutoff_columns() automatically inside the sklearn Pipeline
        # so it executes identically during CV, training, testing, and after unpickling.
        if self.cutoffs:
            steps.append(
                ("cutoffs", FunctionTransformer(add_cutoff_columns, kw_args={"cutoffs": self.cutoffs}))
            )
        steps += [
            # Step 2: fill NaN temperatures
            ("impute", SimpleImputer(strategy=self.impute_strategy)),
            # Step 3: standardize features to mean=0, std=1 (required by Logistic Regression L2 penalty)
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
        self._require_fitted()  # ensures fit() or load() has already run
        # Runs cutoffs -> impute -> scale -> LogisticRegression automatically on X.
        return self.pipeline.predict_proba(X)

    def predict(self, X, threshold=None):
        """Predict 0 or 1 per row: 1 when the chance of maintenance >= threshold."""
        # Called by src/train.py -> threshold_check() with explicit threshold=t (from config.json ->
        # "threshold_selection" -> "thresholds_to_try"), and by train.py -> main() with threshold=None
        # (using self.threshold chosen for recall_target=0.55). Output feeds src/evaluate.py -> Evaluator.evaluate().
        cut = self.threshold if threshold is None else threshold
        return (self.predict_proba(X)[:, 1] >= cut).astype(int)  # column [:, 1] is P(maintenance_required = 1)

    def cross_validate_train(self, X, y):
        """Compare training vs. validation scores on the training data, to check for
        overfitting (train much higher than validation) or underfitting (both low).

        Returns:
            Mean train and validation ("cv") scores for accuracy, balanced_accuracy,
            precision, recall and f1.
        """
        # Used in standalone main() to diagnose bias vs. variance on X_train without touching X_test.
        self._validate_xy(X, y)
        # TimeSeriesSplit keeps chronological order (past folds predict future folds), matching pipeline.py.
        cv = TimeSeriesSplit(n_splits=self.cv_splits)
        metrics = ("accuracy", "balanced_accuracy", "precision", "recall", "f1")
        # Uses tuned pipeline params if already fitted, otherwise fresh baseline pipeline.
        # Note: cross_validate() internally clones estimator per fold, so no fold leaks into another.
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
        # Extract the 1D array of learned weights from the "model" step of the sklearn Pipeline.
        coefs = self.pipeline.named_steps["model"].coef_[0]
        # Read column names from the "impute" step (which sits right after "cutoffs"), so it
        # automatically captures both config.json -> "features" AND the added cutoff columns.
        names = getattr(self.pipeline.named_steps["impute"], "feature_names_in_", feature_names)
        return pd.Series(coefs, index=names).sort_values(key=abs, ascending=False)

    def save(self, path=None):
        """Save the fitted pipeline to a file (model_path from config.json by default)."""
        # Called by src/train.py -> main() and standalone main(); the saved .pkl file can later be
        # loaded by ai_alerts.ipynb or deployment scripts without re-running preprocessing code.
        self._require_fitted()
        save_path = Path(path) if path is not None else self.model_path
        save_path.parent.mkdir(parents=True, exist_ok=True)  # creates saved_model/ folder if missing
        with open(save_path, "wb") as file:
            # Pickles the ENTIRE sklearn Pipeline (cutoffs + imputer + scaler + classifier) together.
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
