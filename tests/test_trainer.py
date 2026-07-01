"""Tests for model training."""

from __future__ import annotations

import pandas as pd

from rent_prediction.config import ProjectConfig
from rent_prediction.data.preprocessing import DataPreprocessor
from rent_prediction.features.engineering import FeatureEngineer
from rent_prediction.models.trainer import ModelTrainer


def test_train_all_returns_best_model(sample_dataframe: pd.DataFrame, config: ProjectConfig) -> None:
    preprocessor = DataPreprocessor(config)
    cleaned = preprocessor.clean(sample_dataframe)
    enriched = preprocessor.add_floor_feature(cleaned)

    engineer = FeatureEngineer(config)
    features, target = engineer.split_xy(enriched)

    trainer = ModelTrainer(config)
    best = trainer.train_all(features, target)

    assert best.name in config.training["models"]
    assert best.test_rmse >= 0
    assert config.best_model_path.exists()
    assert config.preprocessor_path.exists()

    comparison = trainer.get_comparison_dataframe()
    assert len(comparison) == len(config.training["models"])
