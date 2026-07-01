"""Visualization helpers for model analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from rent_prediction.config import ProjectConfig
from rent_prediction.utils.logger import get_logger

logger = get_logger(__name__)


class Visualizer:
    """Generate evaluation and feature importance plots."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        sns.set_theme(style="whitegrid")

    def plot_model_comparison(self, comparison_df: pd.DataFrame) -> Path:
        """Create bar chart comparing model RMSE scores."""
        output_path = self.config.model_comparison_path
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)

        figure, axis = plt.subplots(figsize=(10, 6))
        melted = comparison_df.melt(
            id_vars=["model"],
            value_vars=["cv_rmse", "test_rmse"],
            var_name="metric",
            value_name="rmse",
        )
        sns.barplot(data=melted, x="model", y="rmse", hue="metric", ax=axis)
        axis.set_title("Model Comparison — RMSE (lower is better)")
        axis.set_xlabel("Model")
        axis.set_ylabel("RMSE")
        axis.tick_params(axis="x", rotation=15)
        figure.tight_layout()
        figure.savefig(output_path, dpi=150)
        plt.close(figure)

        logger.info("Saved model comparison plot to %s", output_path)
        return output_path

    def plot_feature_importance(
        self,
        estimator: Any,
        feature_names: list[str],
    ) -> Path | None:
        """Plot feature importance for tree-based models."""
        importances = self._extract_importances(estimator, len(feature_names))
        if importances is None:
            logger.warning("Feature importance not available for this model.")
            return None

        output_path = self.config.feature_importance_path
        self.config.reports_dir.mkdir(parents=True, exist_ok=True)

        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        ).sort_values("importance", ascending=True)

        figure, axis = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=importance_df,
            x="importance",
            y="feature",
            hue="feature",
            ax=axis,
            palette="viridis",
            legend=False,
        )
        axis.set_title("Feature Importance")
        axis.set_xlabel("Importance")
        axis.set_ylabel("Feature")
        figure.tight_layout()
        figure.savefig(output_path, dpi=150)
        plt.close(figure)

        logger.info("Saved feature importance plot to %s", output_path)
        return output_path

    @staticmethod
    def _extract_importances(
        estimator: Any,
        feature_count: int,
    ) -> np.ndarray | None:
        model = estimator
        if hasattr(estimator, "named_steps"):
            model = estimator.named_steps.get("model", estimator)

        if hasattr(model, "feature_importances_"):
            return np.asarray(model.feature_importances_)

        if hasattr(model, "coef_"):
            coefficients = np.asarray(model.coef_).reshape(-1)
            if len(coefficients) == feature_count:
                return np.abs(coefficients)

        return None
