"""Tests for rent prediction inference."""

from __future__ import annotations

import pandas as pd

from rent_prediction.config import ProjectConfig
from rent_prediction.data.preprocessing import DataPreprocessor
from rent_prediction.features.engineering import FeatureEngineer
from rent_prediction.models.predictor import RentPredictor
from rent_prediction.models.trainer import ModelTrainer


def test_predict_after_training(sample_dataframe: pd.DataFrame, config: ProjectConfig) -> None:
    preprocessor = DataPreprocessor(config)
    enriched = preprocessor.add_floor_feature(preprocessor.clean(sample_dataframe))
    engineer = FeatureEngineer(config)
    features, target = engineer.split_xy(enriched)

    trainer = ModelTrainer(config)
    trainer.train_all(features, target)

    predictor = RentPredictor(config)
    prediction = predictor.predict(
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

    assert prediction > 0
