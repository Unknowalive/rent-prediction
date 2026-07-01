"""Tests for model evaluation."""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import Ridge

from rent_prediction.config import ProjectConfig
from rent_prediction.data.preprocessing import DataPreprocessor
from rent_prediction.features.engineering import FeatureEngineer
from rent_prediction.models.evaluator import ModelEvaluator


def test_evaluate_metrics(sample_dataframe: pd.DataFrame, config: ProjectConfig) -> None:
    preprocessor = DataPreprocessor(config)
    enriched = preprocessor.add_floor_feature(preprocessor.clean(sample_dataframe))
    engineer = FeatureEngineer(config)
    features, target = engineer.split_xy(enriched)

    model = Ridge(alpha=1.0)
    model.fit(features, target)

    evaluator = ModelEvaluator(config)
    metrics = evaluator.evaluate(model, features, target)

    assert metrics.rmse >= 0
    assert metrics.mae >= 0
    assert -1.0 <= metrics.r2 <= 1.0
