"""Model evaluation utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score

from rent_prediction.config import ProjectConfig
from rent_prediction.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class EvaluationMetrics:
    """Regression evaluation metrics."""

    rmse: float
    mae: float
    r2: float
    cv_rmse_mean: float
    cv_rmse_std: float

    def to_dict(self) -> dict[str, float]:
        return {
            "rmse": self.rmse,
            "mae": self.mae,
            "r2": self.r2,
            "cv_rmse_mean": self.cv_rmse_mean,
            "cv_rmse_std": self.cv_rmse_std,
        }


class ModelEvaluator:
    """Evaluate trained regression models."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def evaluate(
        self,
        estimator: Any,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> EvaluationMetrics:
        """Compute hold-out and cross-validation metrics."""
        predictions = estimator.predict(features)

        rmse = float(np.sqrt(mean_squared_error(target, predictions)))
        mae = float(mean_absolute_error(target, predictions))
        r2 = float(r2_score(target, predictions))

        cv_scores = cross_val_score(
            estimator,
            features,
            target,
            cv=int(self.config.training["cv_folds"]),
            scoring=self.config.training["scoring"],
            n_jobs=int(self.config.training["n_jobs"]),
        )
        cv_rmse = abs(cv_scores)
        metrics = EvaluationMetrics(
            rmse=rmse,
            mae=mae,
            r2=r2,
            cv_rmse_mean=float(cv_rmse.mean()),
            cv_rmse_std=float(cv_rmse.std()),
        )

        logger.info(
            "Evaluation | RMSE=%.2f | MAE=%.2f | R2=%.4f | CV RMSE=%.2f (+/- %.2f)",
            metrics.rmse,
            metrics.mae,
            metrics.r2,
            metrics.cv_rmse_mean,
            metrics.cv_rmse_std,
        )
        return metrics

    def load_saved_metrics(self) -> dict[str, Any]:
        """Load metrics JSON generated during training."""
        metrics_path = self.config.metrics_path
        if not metrics_path.exists():
            raise FileNotFoundError(
                f"Metrics file not found: {metrics_path}"
            )
        with open(metrics_path, encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def format_currency(value: float) -> str:
        """Format rent value in Indian Rupees."""
        return f"₹{value:,.0f}"
