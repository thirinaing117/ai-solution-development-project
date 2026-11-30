"""Scores the models' predictions and compares them in one table.

This file does not train or predict. train.py gives it the real and predicted values,
and it turns them into scores.

Rules (from the EDA):
- Recall comes first: a missed breakdown costs more than a false alarm.
- Precision, F1 and the confusion matrix are reported too. Accuracy is never judged alone
  (a model that always says "no maintenance" already gets about 80 %).
- Sensor-only models should reach about 41-45 % recall at threshold 0.5. Much higher
  probably means data leakage.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


class Evaluator:
    """Scores each model and compares them."""

    def evaluate(self, name, y_true, y_pred):
        """Score one model. Returns a dict of scores and confusion-matrix counts."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        return {
            "model": name,
            "recall": recall_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred),
            "accuracy": accuracy_score(y_true, y_pred),
            "false_alarms": fp,
            "missed": fn,
            "tn": tn,
            "tp": tp,
        }

    def report(self, result):
        """Print one model's scores and confusion matrix."""
        print(f"=== {result['model']} (test set) ===")
        for score in ["recall", "precision", "f1", "accuracy"]:
            print(f"{score:<10} {result[score]:.3f}")
        print("\nConfusion matrix:")
        print(f"  correct 'no maintenance' (TN): {result['tn']:,}")
        print(f"  false alarms             (FP): {result['false_alarms']:,}")
        print(f"  missed maintenance       (FN): {result['missed']:,}")
        print(f"  caught maintenance       (TP): {result['tp']:,}")

    def compare(self, results):
        """Put every model's result in one table, highest recall first.

        Extra keys in a result (like "threshold") become extra columns.
        """
        table = pd.DataFrame(results).drop(columns=["tn", "tp"])
        return table.sort_values("recall", ascending=False).reset_index(drop=True)

    def save(self, table, path):
        """Save a table as a CSV, creating the folder if needed."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, float_format="%.4f")
