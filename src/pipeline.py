"""Task 2 data pipeline: load the machine readings through SQLite, clean them and split by time.

Cleaning follows the decisions in eda.ipynb (section 9). Only row-by-row steps happen here.
Steps that learn a value from the data (filling temperature with the median, scaling) must be
fitted on the training set only, so they belong in each model's sklearn Pipeline, after the split.

All settings (paths, features, target, test size, cleaning options) live in config.json, so
experiments need no code changes.

Usage:
    python src/pipeline.py                       # uses config.json in the repo root
    python src/pipeline.py --config other.json   # uses another config file

From another script:
    from pipeline import DataPipeline
    split = DataPipeline().run()
    split.X_train, split.y_train, ...
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.json"


@dataclass
class DataSplit:
    """The train/test split produced by DataPipeline.run().

    Attributes:
        X_train: Feature columns of the older readings, used for training.
        X_test: Feature columns of the newer readings, used for testing.
        y_train: Target values for X_train.
        y_test: Target values for X_test.
        train_df: All columns of the training rows (keeps timestamp and machine_id for reporting).
        test_df: All columns of the test rows (keeps timestamp and machine_id for reporting).
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_df: pd.DataFrame
    test_df: pd.DataFrame


class DataPipeline:
    """Loads the machine readings from SQLite, cleans them and splits them by time.

    The SQLite database is built from the CSV the first time it is needed. Every setting is
    read from a JSON config file (see config.json).

    Attributes:
        config: The parsed configuration.
        csv_path: Path of the raw CSV file.
        db_path: Path of the SQLite database built from the CSV.
        table: Name of the SQLite table holding the readings.
        timestamp_column: Column used to sort the readings and split them by time.
        features: Columns given to the models.
        target: Column the models predict.
        test_size: Share of the newest readings kept for testing (between 0 and 1).
    """

    REQUIRED_KEYS = ("data", "cleaning", "features", "target", "split")

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        """Read and validate the configuration.

        Args:
            config_path: Path of the JSON config file. Relative data paths inside it are
                resolved from the repository root.

        Raises:
            FileNotFoundError: If the config file does not exist.
            ValueError: If the config file is not valid JSON or a setting is invalid.
            KeyError: If a required setting is missing.
        """
        self.config = self._load_config(Path(config_path))
        try:
            data = self.config["data"]
            self.csv_path = ROOT / data["csv_path"]
            self.db_path = ROOT / data["db_path"]
            self.table = data["table"]
            self.timestamp_column = data["timestamp_column"]
            self.features = list(self.config["features"])
            self.target = self.config["target"]
            self.test_size = self.config["split"]["test_size"]
            self.cleaning = self.config["cleaning"]
        except KeyError as err:
            raise KeyError(f"Missing setting in config file: {err}") from err
        self._validate_config()

    @classmethod
    def _load_config(cls, config_path: Path) -> dict[str, Any]:
        """Read the JSON config file.

        Args:
            config_path: Path of the JSON config file.

        Returns:
            The configuration as a dictionary.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not valid JSON or a top-level section is missing.
        """
        try:
            with open(config_path, encoding="utf-8") as file:
                config = json.load(file)
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Config file not found: {config_path}") from err
        except json.JSONDecodeError as err:
            raise ValueError(f"Config file {config_path} is not valid JSON: {err}") from err

        missing = [key for key in cls.REQUIRED_KEYS if key not in config]
        if missing:
            raise ValueError(f"Config file {config_path} is missing sections: {missing}")
        return config

    def _validate_config(self) -> None:
        """Check that the settings have sensible types and values.

        Raises:
            TypeError: If a setting has the wrong type.
            ValueError: If a setting has an impossible value.
        """
        if not self.features or not all(isinstance(col, str) for col in self.features):
            raise TypeError("'features' must be a non-empty list of column names")
        if self.target in self.features:
            raise ValueError(f"The target '{self.target}' must not also be a feature")
        if isinstance(self.test_size, bool) or not isinstance(self.test_size, (int, float)):
            raise TypeError(f"'split.test_size' must be a number, got {self.test_size!r}")
        if not 0 < self.test_size < 1:
            raise ValueError(f"'split.test_size' must be between 0 and 1, got {self.test_size}")
        if "temperature_missing" in self.features and not self.cleaning.get(
            "add_temperature_missing", False
        ):
            raise ValueError(
                "'temperature_missing' is listed in 'features' but "
                "'cleaning.add_temperature_missing' is false"
            )

    def _table_exists(self) -> bool:
        """Check whether the readings table exists in the SQLite database.

        Returns:
            True if the database file exists and holds the table, otherwise False.
        """
        if not self.db_path.exists():
            return False
        with closing(sqlite3.connect(self.db_path)) as conn:
            row = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (self.table,),
            ).fetchone()
        return row is not None

    def build_database(self) -> None:
        """Create the SQLite table from the CSV, unless it already exists.

        Checks for the table itself (not just the file), so an empty or broken database
        file is filled in rather than skipped.

        Raises:
            FileNotFoundError: If the CSV file does not exist.
            ValueError: If the CSV file is empty.
        """
        if self._table_exists():
            return
        try:
            df = pd.read_csv(self.csv_path)
        except FileNotFoundError as err:
            raise FileNotFoundError(f"Raw data file not found: {self.csv_path}") from err
        except pd.errors.EmptyDataError as err:
            raise ValueError(f"Raw data file is empty: {self.csv_path}") from err

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn:
            df.to_sql(self.table, conn, index=False, if_exists="replace")
            conn.commit()
        print(f"Created SQLite table '{self.table}' ({len(df):,} rows) in {self.db_path.name}")

    def load_data(self) -> pd.DataFrame:
        """Read every reading from SQLite, oldest first.

        Builds the database first if it does not exist yet.

        Returns:
            All readings, sorted by timestamp, with the timestamp parsed as a date.

        Raises:
            KeyError: If the timestamp column is not in the table.
            ValueError: If the table is empty.
        """
        self.build_database()
        with closing(sqlite3.connect(self.db_path)) as conn:
            df = pd.read_sql(f'SELECT * FROM "{self.table}"', conn)

        if df.empty:
            raise ValueError(f"SQLite table '{self.table}' has no rows")
        self._require_columns(df, [self.timestamp_column])
        df[self.timestamp_column] = pd.to_datetime(df[self.timestamp_column])
        return df.sort_values(self.timestamp_column, kind="stable").reset_index(drop=True)

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply the row-by-row cleaning steps from the EDA (section 5).

        Each step uses only the row's own values, so it is safe to run before the split.
        Which steps run is set in the 'cleaning' section of the config.

        Args:
            df: Readings as returned by load_data().

        Returns:
            A cleaned copy of df. The input is not changed.

        Raises:
            TypeError: If df is not a pandas DataFrame.
            KeyError: If a column needed by a cleaning step is missing.
        """
        self._require_dataframe(df)
        df = df.copy()
        if self.cleaning.get("abs_vibration", False):
            # Negative vibration values are real readings with a wrong minus sign (EDA 5.1).
            self._require_columns(df, ["vibration"])
            df["vibration"] = df["vibration"].abs()
        if self.cleaning.get("add_temperature_missing", False):
            # Missing temperatures are riskier than normal readings (EDA 5.2). The gaps are
            # filled later, with the training-set median, inside each model's Pipeline.
            self._require_columns(df, ["temperature"])
            df["temperature_missing"] = df["temperature"].isna().astype(int)
        return df

    def split_by_time(self, df: pd.DataFrame) -> DataSplit:
        """Split the readings by time: older rows train the model, newer rows test it.

        A time split mirrors real use, where the model predicts readings that come after the
        ones it was trained on (EDA section 8).

        Args:
            df: Cleaned readings as returned by clean().

        Returns:
            A DataSplit holding the features, targets and full rows of each part.

        Raises:
            TypeError: If df is not a pandas DataFrame.
            KeyError: If a feature, the target or the timestamp column is missing.
            ValueError: If either part of the split would be empty.
        """
        self._require_dataframe(df)
        self._require_columns(df, [self.timestamp_column, self.target, *self.features])

        df = df.sort_values(self.timestamp_column, kind="stable")
        cut = int(len(df) * (1 - self.test_size))
        if cut == 0 or cut == len(df):
            raise ValueError(
                f"test_size {self.test_size} leaves an empty part for {len(df)} rows"
            )
        train_df, test_df = df.iloc[:cut], df.iloc[cut:]
        return DataSplit(
            X_train=train_df[self.features],
            X_test=test_df[self.features],
            y_train=train_df[self.target],
            y_test=test_df[self.target],
            train_df=train_df,
            test_df=test_df,
        )

    def run(self) -> DataSplit:
        """Run the whole data pipeline: load from SQLite, clean, split by time.

        Returns:
            The train/test split, ready for the models.
        """
        return self.split_by_time(self.clean(self.load_data()))

    @staticmethod
    def _require_dataframe(df: Any) -> None:
        """Check that df is a pandas DataFrame.

        Args:
            df: The object to check.

        Raises:
            TypeError: If df is not a pandas DataFrame.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}")

    @staticmethod
    def _require_columns(df: pd.DataFrame, columns: list[str]) -> None:
        """Check that df has all the given columns.

        Args:
            df: The data to check.
            columns: Column names that must be present.

        Raises:
            KeyError: If any column is missing, listing all missing columns.
        """
        missing = [col for col in columns if col not in df.columns]
        if missing:
            raise KeyError(f"Missing columns in data: {missing}")


def summarise(pipeline: DataPipeline, split: DataSplit) -> None:
    """Print a short summary of the split, to check the data step on its own.

    Args:
        pipeline: The pipeline that produced the split (for its settings).
        split: The split to describe.
    """
    ts = pipeline.timestamp_column
    print(f"Loaded {len(split.train_df) + len(split.test_df):,} rows from SQLite table '{pipeline.table}'")
    print(f"Features ({len(pipeline.features)}): {', '.join(pipeline.features)}")
    for name, part, y in [("Train", split.train_df, split.y_train), ("Test", split.test_df, split.y_test)]:
        line = (
            f"{name}: {len(part):,} rows | {part[ts].min()} to {part[ts].max()} | "
            f"maintenance {y.mean() * 100:.1f} %"
        )
        if "temperature_missing" in part.columns:
            line += f" | missing temperature {part['temperature_missing'].sum():,}"
        print(line)


def main() -> None:
    """Run the data pipeline from the command line and print a summary."""
    parser = argparse.ArgumentParser(description="Load, clean and split the machine readings.")
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="Path of the JSON config file (default: config.json in the repo root)",
    )
    args = parser.parse_args()

    pipeline = DataPipeline(args.config)
    summarise(pipeline, pipeline.run())


if __name__ == "__main__":
    main()
