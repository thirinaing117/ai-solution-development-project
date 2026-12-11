"""Train every available model, score it on the test set and compare them.

Models: Random Forest, Logistic Regression, Decision Tree (see MODELS). A model whose file
or class has not been written yet is skipped, so this runs with any number of them.

For each model:
  0. Tune (only with --tune): random or grid search over config.json "tuning" -> "search_space",
     scored with time-ordered cross-validation on the training data. Saves every setting
     tried to a CSV and uses the best one for this run (config.json is not changed).
  1. Threshold check: train on the older training rows and score the newest training rows
     (the test set is not used). A table shows each threshold in "threshold_selection" ->
     "thresholds_to_try". Every model then gets its threshold by the same rule: the highest
     threshold whose validation recall reaches "recall_target", so all models are compared
     at about the same recall.
  2. Final model: train on all training rows, score on the test set.
Then all models are compared in one table (saved to outputs/model_comparison.csv).

A new model needs a class like RandomForestModel (src/models/randomforest.py) with:
name, CONFIG_KEY, __init__(config), build(), fit(X, y), predict(X, threshold=None),
and the attributes params, threshold and pipeline (the fitted sklearn Pipeline).

Usage:
    python src/train.py            # use the "params" in config.json
    python src/train.py --tune     # tune first, then use the best settings
"""

import argparse  # reads the --tune and --config options from the command line
import copy  # makes safe copies of the config, so the original is never changed
import importlib  # imports each model file by name
import json  # prints the best settings in the same format as config.json
import math  # rounds the chosen threshold down

import pandas as pd  # tables of results
from sklearn.metrics import precision_recall_curve  # recall at every possible threshold
from sklearn.model_selection import (
    GridSearchCV,  # tries every combination of settings
    RandomizedSearchCV,  # tries a random sample of combinations
    TimeSeriesSplit,  # cross-validation that keeps the time order
    cross_val_score,  # scores one set of settings with cross-validation
)

from evaluate import Evaluator  # turns predictions into scores and tables
from pipeline import DEFAULT_CONFIG_PATH, ROOT, DataPipeline  # loads, cleans and splits the data

# Every model the pipeline knows about: (file to import, class inside that file).
MODELS = [
    ("models.randomforest", "RandomForestModel"),
    ("models.logisticregression", "LogisticRegressionModel"),
    ("models.decisiontree", "DecisionTreeModel"),
]

# Used only if config.json has no "threshold_selection" section.
DEFAULT_THRESHOLDS = [0.5, 0.45, 0.4, 0.35, 0.3]


def load_models():
    """Return the model classes that have been written so far."""
    found = []
    for module_name, class_name in MODELS:
        try:
            module = importlib.import_module(module_name)  # e.g. import models.randomforest
        except ModuleNotFoundError as err:
            if err.name != module_name:  # a library is missing, not the model file: a real error
                raise
            print(f"Skipping {class_name}: {module_name} does not exist yet")
            continue
        if hasattr(module, class_name):  # the file exists and the class is in it
            found.append(getattr(module, class_name))
        else:
            print(f"Skipping {class_name}: not written yet in {module_name}")
    return found


def with_params(config, model_cls, params):
    """Return a copy of config where the model uses these params."""
    config = copy.deepcopy(config)  # copy, so the caller's config stays the same
    config["models"][model_cls.CONFIG_KEY]["params"] = params
    return config


def with_threshold(config, model_cls, threshold):
    """Return a copy of config where the model uses this decision threshold."""
    config = copy.deepcopy(config)
    config["models"][model_cls.CONFIG_KEY]["threshold"] = threshold
    return config


def threshold_check(model_cls, config, split, evaluator):
    """Fit on the older training rows and check thresholds on the newest ones (test set untouched).

    Returns:
        table: scores for each threshold in "thresholds_to_try", to read and compare.
        chance: the model's predicted chance of maintenance for each validation row.
        y_val: the real answers for the validation rows.
    """
    # Keep the older training rows for fitting and the newest ones for checking.
    cut = int(len(split.X_train) * (1 - config["split"]["validation_size"]))
    model = model_cls(config).fit(split.X_train.iloc[:cut], split.y_train.iloc[:cut])
    X_val, y_val = split.X_train.iloc[cut:], split.y_train.iloc[cut:]

    # The same list of thresholds is shown for every model.
    thresholds = config.get("threshold_selection", {}).get("thresholds_to_try", DEFAULT_THRESHOLDS)
    rows = []
    for t in thresholds:
        # Predict with this threshold and score it like a separate model.
        rows.append(evaluator.evaluate(f"threshold {t}", y_val, model.predict(X_val, threshold=t)))
    table = pd.DataFrame(rows).drop(columns=["tn", "tp"])  # tn/tp are already in the other counts

    chance = model.pipeline.predict_proba(X_val)[:, 1]  # column 1 = chance of "maintenance"
    return table, chance, y_val


def choose_threshold(y_val, chance, recall_target):
    """Pick the highest threshold whose validation recall still reaches recall_target.

    A higher threshold means fewer alarms, so this reaches the recall target with the
    fewest false alarms. Every possible threshold is checked, not just the list in
    config.json, so it works whatever range a model's chances fall in.
    Returns (threshold, reached). If the target can't be reached, returns the threshold
    with the highest recall and False.
    """
    # recall[i] is the recall when flagging every row with chance >= thresholds[i].
    _, recall, thresholds = precision_recall_curve(y_val, chance)
    recall = recall[:-1]  # the last recall value has no threshold, so drop it
    enough = recall >= recall_target  # thresholds that catch enough cases
    if not enough.any():
        return round(float(thresholds.min()), 3), False
    best = float(thresholds[enough].max())  # the highest of those = fewest false alarms
    return math.floor(best * 1000) / 1000, True  # round down to 3 decimals so recall doesn't drop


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
    if not tuning or not tuning.get("enabled", True):  # tuning switched off for this model
        print(f"Tuning is off for {model_cls.name} in config.json, skipping tuning\n")
        return None

    model = model_cls(config)
    method = tuning.get("method", "random")
    rank_by = tuning.get("scoring", "average_precision")  # the score that picks the winner
    # Also record recall and F1, so the CSV shows them next to the ranking score.
    metrics = list(dict.fromkeys([rank_by, "average_precision", "recall", "f1"]))
    cv = TimeSeriesSplit(n_splits=tuning["cv_splits"])  # folds in time order
    # sklearn names a pipeline step's settings "<step>__<setting>", e.g. model__max_depth.
    space = {f"model__{name}": values for name, values in tuning["search_space"].items()}
    if method == "grid":
        search = GridSearchCV(model.build(), space, scoring=metrics, refit=False, cv=cv)
    else:
        search = RandomizedSearchCV(
            model.build(),
            space,
            n_iter=tuning["n_iter"],  # how many random combinations to try
            scoring=metrics,
            refit=False,  # we refit ourselves later, on all training rows
            cv=cv,
            random_state=config["random_state"],  # same random picks every run
        )
    print(f"{method} search, ranked by {rank_by}, {tuning['cv_splits']} time-ordered folds...")
    search.fit(split.X_train, split.y_train)  # runs every combination on every fold

    # Turn sklearn's results into a readable table, best setting first.
    results = pd.DataFrame(search.cv_results_).sort_values(f"rank_test_{rank_by}")
    settings = pd.DataFrame(list(results["params"]), index=results.index, dtype=object)
    names = {"average_precision": "avg_precision", "recall": "recall@0.5", "f1": "f1@0.5"}
    rank_name = names.get(rank_by, rank_by)
    scores = pd.DataFrame({names.get(m, m): results[f"mean_test_{m}"] for m in metrics})
    scores.insert(1, f"{rank_name}_std", results[f"std_test_{rank_by}"])  # spread over folds
    table = pd.concat(
        [settings.rename(columns=lambda name: name.removeprefix("model__")).astype(str), scores],
        axis=1,
    )
    csv_path = ROOT / tuning["results_csv"]
    Evaluator().save(table, csv_path)  # every setting tried, for the report
    print("\nTop 5 settings (mean over folds):")
    print(table.head(5).to_string(index=False, float_format="%.3f"))
    print(f"All {len(table)} settings saved to {csv_path.relative_to(ROOT)}")

    # The winning settings, without sklearn's "model__" prefix.
    best_params = {
        name.removeprefix("model__"): value for name, value in search.cv_results_["params"][results.index[0]].items()
    }

    # Score the hand-picked settings the same way, to show what tuning gained.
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
    # Command-line options: which config file, and whether to tune first.
    parser = argparse.ArgumentParser(description="Tune, train and compare the models.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Path of the config file")
    parser.add_argument("--tune", action="store_true", help="Tune the settings first")
    args = parser.parse_args()

    models = load_models()  # the model classes that exist so far
    if not models:
        print("No models are written yet, nothing to train.")
        return

    pipeline = DataPipeline(args.config)
    split = pipeline.run()  # load from SQLite, clean, split by time
    config = pipeline.config
    evaluator = Evaluator()
    recall_target = config.get("threshold_selection", {}).get("recall_target")  # None = keep config threshold
    print(f"\nTrain rows: {len(split.X_train):,} | Test rows: {len(split.X_test):,}")

    results = []  # one row of test scores per model
    for model_cls in models:
        print(f"\n{'#' * 20} {model_cls.name} {'#' * 20}\n")
        model_config = config  # replaced below if tuning or the threshold check changes it

        # Step 0: tune (only with --tune).
        if args.tune:
            print("=== Tuning (time-ordered cross-validation on the training data) ===")
            best_params = tune(model_cls, config, split)
            if best_params:
                model_config = with_params(config, model_cls, best_params)

        # Step 1: threshold check on the newest training rows, then pick the threshold.
        print("=== Threshold check (validation slice of the training data) ===")
        table, chance, y_val = threshold_check(model_cls, model_config, split, evaluator)
        print(table.to_string(index=False, float_format="%.3f"))
        if recall_target is not None:
            threshold, reached = choose_threshold(y_val, chance, recall_target)
            if reached:
                print(f"\nChosen threshold: {threshold} (highest with validation recall >= {recall_target})")
            else:
                print(f"\nNo threshold reaches recall {recall_target}, using the highest-recall one: {threshold}")
            model_config = with_threshold(model_config, model_cls, threshold)

        # Step 2: train on all training rows and score once on the test set.
        model = model_cls(model_config)
        print(f"\nTraining {model.name} with {model.params}, threshold {model.threshold}...\n")
        model.fit(split.X_train, split.y_train)
        result = evaluator.evaluate(model.name, split.y_test, model.predict(split.X_test))
        result["threshold"] = model.threshold  # show the threshold in the comparison table
        evaluator.report(result)
        results.append(result)

        if hasattr(model, "save"):  # only models that can save themselves are saved
            print(f"\nSaved fitted model to {model.save()}")

    # Step 3: put every model in one table and save it.
    comparison = evaluator.compare(results)
    print(f"\n=== Model comparison (test set, {len(results)} model(s)) ===")
    print(comparison.to_string(index=False, float_format="%.3f"))
    csv_path = ROOT / config["outputs"]["comparison_csv"]
    evaluator.save(comparison, csv_path)
    print(f"Saved to {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":  # only runs when started as a script, not when imported
    main()
