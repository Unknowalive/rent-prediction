"""Tests for feature engineering."""

from __future__ import annotations

import pandas as pd

from rent_prediction.config import ProjectConfig
from rent_prediction.features.engineering import FeatureEngineer


def test_prepare_features(sample_dataframe: pd.DataFrame, config: ProjectConfig) -> None:
    from rent_prediction.data.preprocessing import DataPreprocessor

    preprocessor = DataPreprocessor(config)
    cleaned = preprocessor.clean(sample_dataframe)
    enriched = preprocessor.add_floor_feature(cleaned)

    engineer = FeatureEngineer(config)
    features = engineer.prepare_features(enriched)
    target = engineer.prepare_target(enriched)

    assert features.shape[0] == len(enriched)
    assert len(target) == len(enriched)
    assert list(features.columns) == engineer.feature_names


def test_build_input_record(config: ProjectConfig) -> None:
    engineer = FeatureEngineer(config)
    record = engineer.build_input_record(
        {
            "bhk": 2,
            "size": 1000,
            "floor_level": 2,
            "area_type": "Super Area",
            "city": "Delhi",
            "furnishing_status": "Semi-Furnished",
            "tenant_preferred": "Family",
            "bathroom": 2,
        }
    )
    assert record.shape == (1, len(engineer.feature_names))
