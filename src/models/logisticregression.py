"""Logistic Regression model class for the predictive maintenance ML pipeline.

Wraps median imputation, feature scaling, and LogisticRegression inside a single
scikit-learn Pipeline so all fitted statistics are learned from X_train only.

Usage (standalone preliminary check):
    python src/models/logisticregression.py
    python src/models/logisticregression.py --config config.json

From train.py:
    from models.logisticregression import LogisticRegressionModel
    model = LogisticRegressionModel()
    model.train(split.X_train, split.y_train)
    model.save()
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.json"


class LogisticRegressionModel:
    """Configurable Logistic Regression classifier with built-in preprocessing.

    Attributes:
        config_path: Path to the JSON configuration file.
        model_cfg: Parsed 'logistic_regression' section from config.json.
        impute_strategy: Strategy passed to SimpleImputer (e.g. 'median').
        model_path: Default path for saving/loading the fitted pipeline.
        params: Default LogisticRegression hyperparameters.
        tuning_cfg: Settings for GridSearchCV / RandomizedSearchCV.
        model: Fitted sklearn Pipeline once train() or load() has run.
        best_params_: Optimal parameters found during tuning, if enabled.
    """

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        """Load and validate the logistic_regression settings from config.json.

        Args:
            config_path: Path to the JSON config file.

        Raises:
            FileNotFoundError: If config_path does not exist.
            ValueError: If the JSON is invalid or 'logistic_regression' is missing.
            KeyError: If a required setting inside 'logistic_regression' is missing.
        """
        self.config_path = Path(config_path)
        full_config = self._load_config(self.config_path)
        if "logistic_regression" not in full_config:
            raise ValueError(
                f"Config file {self.config_path} is missing the 'logistic_regression' section"
            )

        self.model_cfg: dict[str, Any] = full_config["logistic_regression"]
        try:
            self.impute_strategy: str = self.model_cfg.get("impute_strategy", "median")
            self.model_path: Path = ROOT / self.model_cfg["model_path"]
            self.params: dict[str, Any] = dict(self.model_cfg["params"])
            self.tuning_cfg: dict[str, Any] = dict(self.model_cfg.get("tuning", {}))
        except KeyError as err:
            raise KeyError(f"Missing setting in 'logistic_regression' config: {err}") from err

        self.model: Pipeline | None = None
        self.best_params_: dict[str, Any] | None = None

    @staticmethod
    def _load_config(config_path: Path) -> dict[str, Any]:
        """Read and parse the JSON configuration file."""
        try:
            with open(config_path, encoding="utf-8") as file:
                return json.load(file)
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Config file not found: {config_path}") from err
        except json.JSONDecodeError as err:
            raise ValueError(f"Config file {config_path} is not valid JSON: {err}") from err

    def build_pipeline(self, **param_overrides: Any) -> Pipeline:
        """Create an unfitted sklearn Pipeline: impute -> scale -> LogisticRegression.

        Args:
            **param_overrides: Optional hyperparameters overriding config defaults.

        Returns:
            An unfitted scikit-learn Pipeline.
        """
        lr_params = {**self.params, **param_overrides}
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy=self.impute_strategy)),
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(**lr_params)),
            ]
        )

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Fit the model on training data, running hyperparameter tuning if enabled.

        Args:
            X_train: Training feature matrix (may contain NaNs in temperature).
            y_train: Training target labels.

        Returns:
            The fitted sklearn Pipeline.

        Raises:
            ValueError: If X_train or y_train is empty or lengths do not match.
        """
        self._validate_xy(X_train, y_train)

        if self.tuning_cfg.get("enabled", False):
            return self.tune(X_train, y_train)

        pipeline = self.build_pipeline()
        pipeline.fit(X_train, y_train)
        self.model = pipeline
        return self.model

    def tune(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Tune hyperparameters using GridSearchCV or RandomizedSearchCV.

        Args:
            X_train: Training feature matrix.
            y_train: Training target labels.

        Returns:
            The best fitted Pipeline found by cross-validation.

        Raises:
            ValueError: If tuning method is unsupported or param_grid is empty.
        """
        self._validate_xy(X_train, y_train)
        raw_grid = self.tuning_cfg.get("param_grid", {})
        if not raw_grid:
            raise ValueError("'logistic_regression.tuning.param_grid' cannot be empty")

        # Prefix parameter names with 'classifier__' so sklearn routes them to LogisticRegression
        prefixed_grid = {f"classifier__{k}": v for k, v in raw_grid.items()}
        cv_folds = int(self.tuning_cfg.get("cv_folds", 5))
        scoring = self.tuning_cfg.get("scoring", "f1")
        method = self.tuning_cfg.get("method", "grid").lower()
        seed = self.params.get("random_state", 42)

        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        base_pipeline = self.build_pipeline()

        if method == "grid":
            search = GridSearchCV(
                estimator=base_pipeline,
                param_grid=prefixed_grid,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
            )
        elif method == "random":
            search = RandomizedSearchCV(
                estimator=base_pipeline,
                param_distributions=prefixed_grid,
                n_iter=int(self.tuning_cfg.get("n_iter", 10)),
                cv=cv,
                scoring=scoring,
                random_state=seed,
                n_jobs=-1,
            )
        else:
            raise ValueError(f"Unsupported tuning method '{method}'. Use 'grid' or 'random'.")

        search.fit(X_train, y_train)
        self.model = search.best_estimator_
        self.best_params_ = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }
        return self.model

    def cross_validate_train(self, X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, float]:
        """Compare training vs. cross-validation scores to assess bias and variance.

        Args:
            X_train: Training feature matrix.
            y_train: Training target labels.

        Returns:
            Dictionary of mean train and CV scores for accuracy, balanced_accuracy,
            precision, recall, and f1.
        """
        self._validate_xy(X_train, y_train)
        cv_folds = int(self.tuning_cfg.get("cv_folds", 5))
        seed = self.params.get("random_state", 42)
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

        estimator = self.model if self.model is not None else self.build_pipeline()
        metrics = ("accuracy", "balanced_accuracy", "precision", "recall", "f1")
        results = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=metrics,
            return_train_score=True,
            n_jobs=-1,
        )

        summary: dict[str, float] = {}
        for metric in metrics:
            summary[f"train_{metric}"] = float(np.mean(results[f"train_{metric}"]))
            summary[f"cv_{metric}"] = float(np.mean(results[f"test_{metric}"]))
        return summary

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict binary maintenance labels (0 or 1).

        Raises:
            RuntimeError: If called before train() or load().
        """
        self._require_fitted()
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities for maintenance_required.

        Raises:
            RuntimeError: If called before train() or load().
        """
        self._require_fitted()
        return self.model.predict_proba(X)

    def get_feature_coefficients(self, feature_names: list[str]) -> pd.Series:
        """Return standardized logistic regression coefficients sorted by magnitude."""
        self._require_fitted()
        coefs = self.model.named_steps["classifier"].coef_[0]
        return pd.Series(coefs, index=feature_names).sort_values(key=abs, ascending=False)

    def save(self, path: str | Path | None = None) -> Path:
        """Serialize the fitted pipeline to disk using pickle.

        Args:
            path: Destination file path. Defaults to model_path from config.json.

        Returns:
            Path where the model was saved.
        """
        self._require_fitted()
        save_path = Path(path) if path is not None else self.model_path
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as file:
            pickle.dump(self.model, file)
        return save_path

    def load(self, path: str | Path | None = None) -> Pipeline:
        """Load a previously saved pipeline from disk.

        Raises:
            FileNotFoundError: If the model file does not exist.
        """
        load_path = Path(path) if path is not None else self.model_path
        try:
            with open(load_path, "rb") as file:
                self.model = pickle.load(file)
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Saved model not found: {load_path}") from err
        return self.model

    def _require_fitted(self) -> None:
        """Ensure the model has been trained or loaded before inference."""
        if self.model is None:
            raise RuntimeError("Model is not fitted yet. Call train() or load() first.")

    @staticmethod
    def _validate_xy(X: pd.DataFrame, y: pd.Series) -> None:
        """Verify X and y are non-empty and aligned in length."""
        if len(X) == 0 or len(y) == 0:
            raise ValueError("Training features and target cannot be empty")
        if len(X) != len(y):
            raise ValueError(f"Mismatched lengths: X has {len(X)} rows, y has {len(y)} rows")


def main() -> None:
    """Run a standalone training and cross-validation sanity check on X_train only."""
    # Allow importing DataPipeline from src/ when running this script directly
    src_dir = str(ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from pipeline import DataPipeline

    parser = argparse.ArgumentParser(description="Train and cross-validate Logistic Regression.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    args = parser.parse_args()

    data_pipeline = DataPipeline(args.config)
    split = data_pipeline.run()

    lr_model = LogisticRegressionModel(args.config)

    print("--- 1. Baseline Logistic Regression (5-fold CV on X_train) ---")
    baseline_scores = lr_model.cross_validate_train(split.X_train, split.y_train)
    for key, val in baseline_scores.items():
        print(f"  {key:<24}: {val:.4f}")

    print("\n--- 2. Training / Tuning Logistic Regression ---")
    lr_model.train(split.X_train, split.y_train)
    if lr_model.best_params_:
        print(f"  Best params: {lr_model.best_params_}")

    tuned_scores = lr_model.cross_validate_train(split.X_train, split.y_train)
    print("\n--- 3. Tuned Model (5-fold CV on X_train) ---")
    for key, val in tuned_scores.items():
        print(f"  {key:<24}: {val:.4f}")

    print("\n--- 4. Standardized Feature Coefficients ---")
    print(lr_model.get_feature_coefficients(data_pipeline.features).round(4))

    saved_to = lr_model.save()
    print(f"\nSaved fitted pipeline to: {saved_to}")


if __name__ == "__main__":
    main()