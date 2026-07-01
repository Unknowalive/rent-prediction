"""Data loading and preprocessing."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from rent_prediction.config import ProjectConfig
from rent_prediction.utils.logger import get_logger

logger = get_logger(__name__)


class DataLoadError(Exception):
    """Raised when data cannot be loaded."""


class DataValidationError(Exception):
    """Raised when data fails validation checks."""


class DataPreprocessor:
    """Load, validate, and clean house rent dataset."""

    FLOOR_PATTERN = re.compile(r"(\d+|Ground)", re.IGNORECASE)

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self._required_columns = (
            list(config.data["feature_columns"])
            + [config.data["target_column"]]
        )

    def load(self, file_path: Path | None = None) -> pd.DataFrame:
        """Load CSV data from disk."""
        path = file_path or self.config.data_file_path
        logger.info("Loading dataset from %s", path)

        if not path.exists():
            raise DataLoadError(
                f"Dataset not found at {path}. "
                "Run `python scripts/generate_sample_data.py` first."
            )

        try:
            dataframe = pd.read_csv(path)
        except pd.errors.ParserError as exc:
            raise DataLoadError(f"Failed to parse CSV: {exc}") from exc

        logger.info("Loaded %d rows and %d columns", *dataframe.shape)
        return dataframe

    def validate(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Validate schema and basic data quality."""
        missing_columns = [
            column for column in self._required_columns
            if column not in dataframe.columns
        ]
        if missing_columns:
            raise DataValidationError(
                f"Missing required columns: {missing_columns}"
            )

        null_counts = dataframe[self._required_columns].isnull().sum()
        if null_counts.any():
            logger.warning(
                "Null values detected:\n%s", null_counts[null_counts > 0]
            )
            dataframe = dataframe.dropna(subset=self._required_columns)

        if dataframe.empty:
            raise DataValidationError("Dataset is empty after validation.")

        logger.info("Validation passed with %d rows", len(dataframe))
        return dataframe

    def clean(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Apply cleaning rules to the dataset."""
        cleaned = dataframe.copy()

        for column in ("BHK", "Size", "Bathroom", self.config.data["target_column"]):
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

        cleaned = cleaned.dropna(subset=self._required_columns)
        cleaned["Floor"] = cleaned["Floor"].astype(str)
        cleaned["Size"] = cleaned["Size"].clip(lower=10)
        cleaned[self.config.data["target_column"]] = cleaned[
            self.config.data["target_column"]
        ].clip(lower=1000)

        drop_columns = self.config.data.get("drop_columns", [])
        existing_drop = [col for col in drop_columns if col in cleaned.columns]
        if existing_drop:
            cleaned = cleaned.drop(columns=existing_drop)

        logger.info("Cleaning complete. Final shape: %s", cleaned.shape)
        return cleaned.reset_index(drop=True)

    def extract_floor_number(self, floor_value: str) -> int:
        """Extract numeric floor from strings like '1 out of 3'."""
        match = self.FLOOR_PATTERN.search(str(floor_value))
        if not match:
            return 0
        token = match.group(1)
        if token.lower() == "ground":
            return 0
        return int(token)

    def add_floor_feature(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Add numeric floor level feature."""
        enriched = dataframe.copy()
        enriched["Floor Level"] = enriched["Floor"].apply(
            self.extract_floor_number
        )
        return enriched

    def run(self, file_path: Path | None = None) -> pd.DataFrame:
        """Execute full preprocessing pipeline."""
        raw = self.load(file_path)
        validated = self.validate(raw)
        cleaned = self.clean(validated)
        return self.add_floor_feature(cleaned)
