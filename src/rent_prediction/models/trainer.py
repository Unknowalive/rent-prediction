"""Model training with cross-validation and hyperparameter tuning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from rent_prediction.config import ProjectConfig
from rent_prediction.features.engineering import FeatureEngineer
from rent_prediction.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ModelResult:
    """Container for a trained model and its metadata."""

    name: str
    estimator: Any
    best_params: dict[str, Any]
    cv_rmse: float
    test_rmse: float
    test_mae: float
    test_r2: float


class ModelTrainingError(Exception):
    """Raised when model training fails."""


class ModelTrainer:
    """Train and compare multiple regression models."""

    MODEL_REGISTRY: dict[str, type] = {
        "Ridge": Ridge,
        "RandomForestRegressor": RandomForestRegressor,
        "GradientBoostingRegressor": GradientBoostingRegressor,
    }

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.feature_engineer = FeatureEngineer(config)
        self.results: list[ModelResult] = []

    def _build_estimator(self, model_key: str) -> tuple[Any, dict[str, Any]]:
        model_config = self.config.training["models"][model_key]
        class_name = model_config["class"]
        if class_name not in self.MODEL_REGISTRY:
            raise ModelTrainingError(f"Unsupported model class: {class_name}")

        estimator_class = self.MODEL_REGISTRY[class_name]
        param_grid = self._normalize_param_grid(model_config["param_grid"])

        if class_name == "Ridge":
            pipeline = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", estimator_class()),
                ]
            )
            prefixed_grid = {f"model__{key}": value for key, value in param_grid.items()}
            return pipeline, prefixed_grid

        return estimator_class(), param_grid

    @staticmethod
    def _normalize_param_grid(param_grid: dict[str, Any]) -> dict[str, Any]:
        normalized: dict[str, Any] = {}
        for key, value in param_grid.items():
            if isinstance(value, list):
                normalized[key] = [None if item == "null" else item for item in value]
            else:
                normalized[key] = value
        return normalized

    def train_all(
        self,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> ModelResult:
        """Train all configured models and return the best performer."""
        x_train, x_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=float(self.config.data["test_size"]),
            random_state=self.config.random_state,
        )

        logger.info(
            "Train/test split: train=%d, test=%d",
            len(x_train),
            len(x_test),
        )

        self.results = []
        for model_key in self.config.training["models"]:
            logger.info("Training model: %s", model_key)
            result = self._train_single(model_key, x_train, y_train, x_test, y_test)
            self.results.append(result)
            logger.info(
                "%s | CV RMSE=%.2f | Test RMSE=%.2f | R2=%.4f",
                result.name,
                result.cv_rmse,
                result.test_rmse,
                result.test_r2,
            )

        best = min(self.results, key=lambda item: item.test_rmse)
        self._persist_artifacts(best, x_train, y_train)
        return best

    def _train_single(
        self,
        model_key: str,
        x_train: pd.DataFrame,
        y_train: pd.Series,
        x_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> ModelResult:
        estimator, param_grid = self._build_estimator(model_key)

        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            cv=int(self.config.training["cv_folds"]),
            scoring=self.config.training["scoring"],
            n_jobs=int(self.config.training["n_jobs"]),
            refit=True,
        )

        try:
            search.fit(x_train, y_train)
        except Exception as exc:
            raise ModelTrainingError(
                f"GridSearchCV failed for {model_key}: {exc}"
            ) from exc

        predictions = search.predict(x_test)
        cv_rmse = abs(float(search.best_score_))
        test_rmse = float(np.sqrt(np.mean((predictions - y_test) ** 2)))
        test_mae = float(np.mean(np.abs(predictions - y_test)))
        ss_res = float(np.sum((y_test - predictions) ** 2))
        ss_tot = float(np.sum((y_test - y_test.mean()) ** 2))
        test_r2 = 1.0 - (ss_res / ss_tot) if ss_tot else 0.0

        return ModelResult(
            name=model_key,
            estimator=search.best_estimator_,
            best_params=search.best_params_,
            cv_rmse=cv_rmse,
            test_rmse=test_rmse,
            test_mae=test_mae,
            test_r2=test_r2,
        )

    def _persist_artifacts(
        self,
        best: ModelResult,
        x_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> None:
        self.config.models_dir.mkdir(parents=True, exist_ok=True)
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(best.estimator, self.config.best_model_path)
        joblib.dump(self.feature_engineer, self.config.preprocessor_path)

        metrics_payload = {
            "best_model": best.name,
            "best_params": best.best_params,
            "cv_rmse": best.cv_rmse,
            "test_rmse": best.test_rmse,
            "test_mae": best.test_mae,
            "test_r2": best.test_r2,
            "feature_names": self.feature_engineer.feature_names,
            "comparison": [
                {
                    "model": result.name,
                    "cv_rmse": result.cv_rmse,
                    "test_rmse": result.test_rmse,
                    "test_mae": result.test_mae,
                    "test_r2": result.test_r2,
                    "best_params": result.best_params,
                }
                for result in self.results
            ],
        }

        with open(self.config.metrics_path, "w", encoding="utf-8") as handle:
            json.dump(metrics_payload, handle, indent=2)

        logger.info("Saved best model to %s", self.config.best_model_path)
        logger.info("Saved metrics to %s", self.config.metrics_path)

    def get_comparison_dataframe(self) -> pd.DataFrame:
        """Return model comparison metrics as a dataframe."""
        if not self.results:
            raise ModelTrainingError("No models have been trained yet.")
        return pd.DataFrame(
            [
                {
                    "model": result.name,
                    "cv_rmse": result.cv_rmse,
                    "test_rmse": result.test_rmse,
                    "test_mae": result.test_mae,
                    "test_r2": result.test_r2,
                }
                for result in self.results
            ]
        )
