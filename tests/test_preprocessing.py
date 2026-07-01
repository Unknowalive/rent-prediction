"""Tests for data preprocessing."""

from __future__ import annotations

import pandas as pd
import pytest

from rent_prediction.config import ProjectConfig
from rent_prediction.data.preprocessing import (
    DataPreprocessor,
    DataValidationError,
)


def test_validate_passes(sample_dataframe: pd.DataFrame, config: ProjectConfig) -> None:
    preprocessor = DataPreprocessor(config)
    validated = preprocessor.validate(sample_dataframe)
    assert len(validated) == len(sample_dataframe)


def test_validate_missing_column_raises(config: ProjectConfig) -> None:
    preprocessor = DataPreprocessor(config)
    bad_frame = pd.DataFrame({"BHK": [1], "Rent": [10000]})
    with pytest.raises(DataValidationError):
        preprocessor.validate(bad_frame)


def test_extract_floor_number(config: ProjectConfig) -> None:
    preprocessor = DataPreprocessor(config)
    assert preprocessor.extract_floor_number("Ground out of 2") == 0
    assert preprocessor.extract_floor_number("3 out of 10") == 3


def test_clean_and_floor_feature(sample_dataframe: pd.DataFrame, config: ProjectConfig) -> None:
    preprocessor = DataPreprocessor(config)
    cleaned = preprocessor.clean(sample_dataframe)
    enriched = preprocessor.add_floor_feature(cleaned)
    assert "Floor Level" in enriched.columns
    assert enriched["Floor Level"].min() >= 0
