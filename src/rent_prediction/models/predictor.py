"""Inference utilities for rent prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from rent_prediction.config import ProjectConfig
from rent_prediction.features.engineering import FeatureEngineer
from rent_prediction.utils.logger import get_logger

logger = get_logger(__name__)


class ModelNotFoundError(Exception):
    """Raised when trained model artifacts are missing."""


class RentPredictor:
    """Load trained model and generate rent predictions."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.model: Any | None = None
        self.feature_engineer: FeatureEngineer | None = None

    def load(self) -> None:
        """Load model and feature engineer from disk."""
        model_path = self.config.best_model_path
        preprocessor_path = self.config.preprocessor_path

        if not model_path.exists():
            raise ModelNotFoundError(
                f"Model not found at {model_path}. Run training first."
            )
        if not preprocessor_path.exists():
            raise ModelNotFoundError(
                f"Preprocessor not found at {preprocessor_path}."
            )

        self.model = joblib.load(model_path)
        self.feature_engineer = joblib.load(preprocessor_path)
        logger.info("Loaded model from %s", model_path)

    def predict(self, payload: dict[str, Any]) -> float:
        """Predict rent for a single property record."""
        if self.model is None or self.feature_engineer is None:
            self.load()

        assert self.feature_engineer is not None
        assert self.model is not None

        features = self.feature_engineer.build_input_record(payload)
        prediction = float(self.model.predict(features)[0])
        logger.info("Predicted rent: %.2f", prediction)
        return prediction

    def predict_batch(self, payloads: list[dict[str, Any]]) -> list[float]:
        """Predict rent for multiple property records."""
        return [self.predict(payload) for payload in payloads]

    @staticmethod
    def clamp_prediction(value: float, minimum: float = 1000.0) -> float:
        """Ensure prediction stays within reasonable bounds."""
        return max(minimum, value)
