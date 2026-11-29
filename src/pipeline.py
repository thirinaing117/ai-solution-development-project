"""Task 2 pipeline: load the machine readings through SQLite, clean them and split by time.

Cleaning follows the decisions in eda.ipynb (section 9). Only row-by-row steps happen here.
Steps that learn a value from the data (filling temperature with the median, scaling) must be
fitted on the training set only, so they belong in the model's sklearn Pipeline, after the split.

Run from anywhere:  python src/pipeline.py
"""

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "proj_machine_readings.csv"
DB_PATH = ROOT / "data" / "machine_readings.db"
TABLE = "machine_readings"

TARGET = "maintenance_required"
# Sensor readings plus the missing-temperature flag. The derived columns (anomaly_flag,
# downtime_risk, predicted_remaining_life, machine_status, failure_type) are left out:
# they make up the target's rule or are only known after a failure (EDA section 6).
FEATURES = [
    "temperature",
    "vibration",
    "humidity",
    "pressure",
    "energy_consumption",
    "temperature_missing",
]
TEST_SIZE = 0.2  # latest 20 % of readings are the test set


def build_database() -> None:
    """Create the SQLite database from the CSV, the first time only."""
    if DB_PATH.exists():
        return
    df = pd.read_csv(CSV_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql(TABLE, conn, index=False, if_exists="replace")
    print(f"Created {DB_PATH.relative_to(ROOT)} ({len(df):,} rows) from {CSV_PATH.name}")


def load_data() -> pd.DataFrame:
    """Read every reading from SQLite, oldest first."""
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql(
            f"SELECT * FROM {TABLE} ORDER BY timestamp",
            conn,
            parse_dates=["timestamp"],
        )


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-by-row cleaning, safe to do before the split (EDA section 5)."""
    df = df.copy()
    # Negative vibration values are real readings with a wrong minus sign (EDA 5.1).
    df["vibration"] = df["vibration"].abs()
    # Missing temperatures are riskier than normal readings, so keep that as a feature (EDA 5.2).
    # The gaps themselves are filled later, with the training-set median.
    df["temperature_missing"] = df["temperature"].isna().astype(int)
    return df


def split_by_time(df: pd.DataFrame):
    """Older readings train the model, newer readings test it (EDA section 8)."""
    df = df.sort_values("timestamp", kind="stable")
    cut = int(len(df) * (1 - TEST_SIZE))
    train, test = df.iloc[:cut], df.iloc[cut:]
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET], train, test


def main() -> None:
    build_database()
    df = clean(load_data())
    X_train, X_test, y_train, y_test, train, test = split_by_time(df)

    print(f"Loaded {len(df):,} rows from SQLite table '{TABLE}'")
    print(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}")
    for name, part, y in [("Train", train, y_train), ("Test", test, y_test)]:
        print(
            f"{name}: {len(part):,} rows | "
            f"{part['timestamp'].min()} to {part['timestamp'].max()} | "
            f"maintenance {y.mean() * 100:.1f} % | "
            f"missing temperature {part['temperature_missing'].sum():,}"
        )


if __name__ == "__main__":
    main()
