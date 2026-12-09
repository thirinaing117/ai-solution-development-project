"""Train every available model, score it on the test set and compare them.

Models: Random Forest, Logistic Regression, Decision Tree (see MODELS). A model whose file
or class has not been written yet is skipped, so this runs with any number of them.

For each model:
  0. Tune (only with --tune): random or grid search over config.json "tuning" -> "search_space",
     scored with time-ordered cross-validation on the training data. Saves every setting
     tried to a CSV and uses the best one for this run (config.json is not changed).
  1. Threshold check: train on the older training rows and try each threshold in
     "thresholds_to_try" on the newest training rows. The test set is not used.
  2. Final model: train on all training rows, score on the test set.
Then all models are compared in one table (saved to outputs/model_comparison.csv).

A new model needs a class like RandomForestModel (src/models/randomforest.py) with:
name, CONFIG_KEY, __init__(config), build(), fit(X, y), predict(X, threshold=None),
and the attributes params and threshold.

Usage:
    python src/train.py            # use the "params" in config.json
    python src/train.py --tune     # tune first, then use the best settings
"""

import argparse
import copy
import importlib
import json

import pandas as pd
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    TimeSeriesSplit,
    cross_val_score,
)

from evaluate import Evaluator
from pipeline import DEFAULT_CONFIG_PATH, ROOT, DataPipeline

MODELS = [
    ("models.randomforest", "RandomForestModel"),
    ("models.logisticregression", "LogisticRegressionModel"),
    ("models.decisiontree", "DecisionTreeModel"),
]


def load_models():
    """Return the model classes that have been written so far."""
    found = []
    for module_name, class_name in MODELS:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as err:
            if err.name != module_name:
                raise
            print(f"Skipping {class_name}: {module_name} does not exist yet")
            continue
        if hasattr(module, class_name):
            found.append(getattr(module, class_name))
        else:
            print(f"Skipping {class_name}: not written yet in {module_name}")
    return found


def with_params(config, model_cls, params):
    """Return a copy of config where the model uses these params."""
    config = copy.deepcopy(config)
    config["models"][model_cls.CONFIG_KEY]["params"] = params
    return config


def threshold_table(model_cls, config, split, evaluator):
    """Score each threshold on the newest part of the training data (test set untouched)."""
    cut = int(len(split.X_train) * (1 - config["split"]["validation_size"]))
    model = model_cls(config).fit(split.X_train.iloc[:cut], split.y_train.iloc[:cut])
    X_val, y_val = split.X_train.iloc[cut:], split.y_train.iloc[cut:]

    thresholds = config["models"][model_cls.CONFIG_KEY].get("thresholds_to_try", [0.5, 0.4, 0.3])
    rows = [
        evaluator.evaluate(f"threshold {t}", y_val, model.predict(X_val, threshold=t))
        for t in thresholds
    ]
    return pd.DataFrame(rows).drop(columns=["tn", "tp"])


def tune(model_cls, config, split):
    """Find better settings with cross-validation on the training data.

    TimeSeriesSplit keeps the time order (train on older rows, score on newer ones), like
    the real train/test split. Settings are ranked by the "scoring" metric in config.json
    (default: average precision, which scores the predicted probabilities and so does not
    depend on the threshold). Returns the best settings, or None if the model has no
    "tuning" section or it has "enabled": false.

    Settings under config.json "models" -> <model> -> "tuning":
        enabled          false = never tune this model (default true)
        method           "random" (n_iter random combinations) or "grid" (every combination)
        scoring          metric that ranks the settings (default "average_precision")
        n_iter           combinations to try with "random"
        cv_splits        number of time-ordered folds
        results_csv      where to save every setting tried
        baseline_params  hand-picked settings to compare against (default: current "params")
        search_space     the values to try for each setting
    """
    tuning = config["models"][model_cls.CONFIG_KEY].get("tuning")
    if not tuning or not tuning.get("enabled", True):
        print(f"Tuning is off for {model_cls.name} in config.json, skipping tuning\n")
        return None

    model = model_cls(config)
    method = tuning.get("method", "random")
    rank_by = tuning.get("scoring", "average_precision")
    metrics = list(dict.fromkeys([rank_by, "average_precision", "recall", "f1"]))
    cv = TimeSeriesSplit(n_splits=tuning["cv_splits"])
    space = {f"model__{name}": values for name, values in tuning["search_space"].items()}
    if method == "grid":
        search = GridSearchCV(model.build(), space, scoring=metrics, refit=False, cv=cv)
    else:
        search = RandomizedSearchCV(
            model.build(),
            space,
            n_iter=tuning["n_iter"],
            scoring=metrics,
            refit=False,
            cv=cv,
            random_state=config["random_state"],
        )
    print(f"{method} search, ranked by {rank_by}, {tuning['cv_splits']} time-ordered folds...")
    search.fit(split.X_train, split.y_train)

    results = pd.DataFrame(search.cv_results_).sort_values(f"rank_test_{rank_by}")
    settings = pd.DataFrame(list(results["params"]), index=results.index, dtype=object)
    names = {"average_precision": "avg_precision", "recall": "recall@0.5", "f1": "f1@0.5"}
    rank_name = names.get(rank_by, rank_by)
    scores = pd.DataFrame({names.get(m, m): results[f"mean_test_{m}"] for m in metrics})
    scores.insert(1, f"{rank_name}_std", results[f"std_test_{rank_by}"])
    table = pd.concat(
        [settings.rename(columns=lambda name: name.removeprefix("model__")).astype(str), scores],
        axis=1,
    )
    csv_path = ROOT / tuning["results_csv"]
    Evaluator().save(table, csv_path)
    print("\nTop 5 settings (mean over folds):")
    print(table.head(5).to_string(index=False, float_format="%.3f"))
    print(f"All {len(table)} settings saved to {csv_path.relative_to(ROOT)}")

    best_params = {
        name.removeprefix("model__"): value for name, value in search.cv_results_["params"][results.index[0]].items()
    }

    baseline = tuning.get("baseline_params", model.params)
    baseline_score = cross_val_score(
        model_cls(with_params(config, model_cls, baseline)).build(),
        split.X_train, split.y_train, cv=cv, scoring=rank_by,
    ).mean()
    print(f"\n{rank_by}: hand-picked {baseline_score:.3f} | best found {table[rank_name].iloc[0]:.3f}")
    print('Best settings (paste into "params" in config.json to keep them):')
    print(json.dumps(best_params, indent=4), "\n")
    return best_params


def main():
    parser = argparse.ArgumentParser(description="Tune, train and compare the models.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path of the config file")
    parser.add_argument("--tune", action="store_true", help="Tune the settings first")
    args = parser.parse_args()

    models = load_models()
    if not models:
        print("No models are written yet, nothing to train.")
        return

    pipeline = DataPipeline(args.config)
    split = pipeline.run()
    config = pipeline.config
    evaluator = Evaluator()
    print(f"\nTrain rows: {len(split.X_train):,} | Test rows: {len(split.X_test):,}")

    results = []
    for model_cls in models:
        print(f"\n{'#' * 20} {model_cls.name} {'#' * 20}\n")
        model_config = config

        if args.tune:
            print("=== Tuning (time-ordered cross-validation on the training data) ===")
            best_params = tune(model_cls, config, split)
            if best_params:
                model_config = with_params(config, model_cls, best_params)

        print("=== Threshold check (validation slice of the training data) ===")
        print(threshold_table(model_cls, model_config, split, evaluator).to_string(index=False, float_format="%.3f"))

        model = model_cls(model_config)
        print(f"\nTraining {model.name} with {model.params}, threshold {model.threshold}...\n")
        model.fit(split.X_train, split.y_train)
        result = evaluator.evaluate(model.name, split.y_test, model.predict(split.X_test))
        result["threshold"] = model.threshold
        evaluator.report(result)
        results.append(result)

        if hasattr(model, "save"):
            print(f"\nSaved fitted model to {model.save()}")

    comparison = evaluator.compare(results)
    print(f"\n=== Model comparison (test set, {len(results)} model(s)) ===")
    print(comparison.to_string(index=False, float_format="%.3f"))
    csv_path = ROOT / config["outputs"]["comparison_csv"]
    evaluator.save(comparison, csv_path)
    print(f"Saved to {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
