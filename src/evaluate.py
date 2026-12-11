"""Scores the models' predictions and compares them in one table.

This file does not train or predict. train.py gives it the real and predicted values,
and it turns them into scores.

Rules (from the EDA):
- Recall comes first: a missed breakdown costs more than a false alarm.
- Precision, F1 and the confusion matrix are reported too. Accuracy is never judged alone
  (a model that always says "no maintenance" already gets about 80 %).
- The sensors alone can only catch about 41-45 % of cases without many false alarms. A model
  that catches far more with high precision probably has data leakage.
"""

from pathlib import Path  # builds file paths that work on Windows and Linux

import pandas as pd  # tables of results
from sklearn.metrics import (
    accuracy_score,  # share of all readings predicted correctly
    confusion_matrix,  # counts of correct/incorrect yes and no predictions
    f1_score,  # balance of recall and precision
    precision_score,  # of the alarms raised, the share that were real
    recall_score,  # of the real maintenance cases, the share we caught
)


class Evaluator:
    """Scores each model and compares them."""

    def evaluate(self, name, y_true, y_pred):
        """Score one model. Returns a dict of scores and confusion-matrix counts."""
        # tn = correct "no", fp = false alarm, fn = missed case, tp = caught case.
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return {
            "model": name,
            "recall": recall_score(y_true, y_pred),  # main score: caught / all real cases
            "precision": precision_score(y_true, y_pred, zero_division=0),  # 0 if no alarms at all
            "f1": f1_score(y_true, y_pred),
            "accuracy": accuracy_score(y_true, y_pred),  # shown, but never judged alone
            "false_alarms": fp,
            "missed": fn,
            "tn": tn,
            "tp": tp,
        }

    def report(self, result):
        """Print one model's scores and confusion matrix."""
        print(f"=== {result['model']} (test set) ===")
        for score in ["recall", "precision", "f1", "accuracy"]:
            print(f"{score:<10} {result[score]:.3f}")  # name padded to line the numbers up
        print("\nConfusion matrix:")
        print(f"  correct 'no maintenance' (TN): {result['tn']:,}")
        print(f"  false alarms             (FP): {result['false_alarms']:,}")
        print(f"  missed maintenance       (FN): {result['missed']:,}")
        print(f"  caught maintenance       (TP): {result['tp']:,}")

    def compare(self, results):
        """Put every model's result in one table, fewest false alarms first.

        train.py sets every model to about the same recall, so the false alarms each one
        needs to get there is what tells them apart. Ties are broken by higher recall.
        Extra keys in a result (like "threshold") become extra columns.
        """
        table = pd.DataFrame(results).drop(columns=["tn", "tp"])  # one row per model
        table = table.sort_values(["false_alarms", "recall"], ascending=[True, False])  # best first
        return table.reset_index(drop=True)  # renumber the rows 0, 1, 2

    def save(self, table, path):
        """Save a table as a CSV, creating the folder if needed."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)  # e.g. create outputs/
        table.to_csv(path, index=False, float_format="%.4f")  # 4 decimals is plenty
