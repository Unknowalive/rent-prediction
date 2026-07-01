"""Feature engineering for rent prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from rent_prediction.config import ProjectConfig
from rent_prediction.utils.logger import get_logger

logger = get_logger(__name__)


class CategoricalMapper(BaseEstimator, TransformerMixin):
    """Map categorical columns to numeric values using configured dictionaries."""

    def __init__(
        self,
        area_type_mapping: dict[str, int],
        city_mapping: dict[str, int],
        furnishing_mapping: dict[str, int],
        tenant_mapping: dict[str, int],
    ) -> None:
        self.area_type_mapping = area_type_mapping
        self.city_mapping = city_mapping
        self.furnishing_mapping = furnishing_mapping
        self.tenant_mapping = tenant_mapping

    def fit(
        self,
        x_data: pd.DataFrame,
        y_target: pd.Series | None = None,
    ) -> CategoricalMapper:
        return self

    def transform(self, x_data: pd.DataFrame) -> pd.DataFrame:
        transformed = x_data.copy()
        mapping_steps: list[tuple[str, dict[str, int]]] = [
            ("Area Type", self.area_type_mapping),
            ("City", self.city_mapping),
            ("Furnishing Status", self.furnishing_mapping),
            ("Tenant Preferred", self.tenant_mapping),
        ]

        for column, mapping in mapping_steps:
            if column in transformed.columns:
                transformed[column] = transformed[column].map(mapping)
                unknown = transformed[column].isna().sum()
                if unknown:
                    logger.warning(
                        "%d unknown values in '%s'; filling with mode",
                        unknown,
                        column,
                    )
                    fill_value = (
                        int(transformed[column].mode(dropna=True).iloc[0])
                        if transformed[column].notna().any()
                        else 0
                    )
                    transformed[column] = transformed[column].fillna(fill_value)

        return transformed


class FeatureEngineer:
    """Prepare model-ready feature matrix and target vector."""

    NUMERIC_FEATURES = [
        "BHK",
        "Size",
        "Floor Level",
        "Area Type",
        "City",
        "Furnishing Status",
        "Tenant Preferred",
        "Bathroom",
    ]

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self.mapper = CategoricalMapper(
            area_type_mapping=config.preprocessing["area_type_mapping"],
            city_mapping=config.preprocessing["city_mapping"],
            furnishing_mapping=config.preprocessing["furnishing_mapping"],
            tenant_mapping=config.preprocessing["tenant_mapping"],
        )

    def prepare_features(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Transform raw dataframe into feature matrix."""
        mapped = self.mapper.transform(dataframe)
        missing = [
            feature for feature in self.NUMERIC_FEATURES
            if feature not in mapped.columns
        ]
        if missing:
            raise ValueError(f"Missing engineered features: {missing}")

        features = mapped[self.NUMERIC_FEATURES].astype(float)
        logger.info("Prepared feature matrix with shape %s", features.shape)
        return features

    def prepare_target(self, dataframe: pd.DataFrame) -> pd.Series:
        """Extract target column."""
        target_column = self.config.data["target_column"]
        target = dataframe[target_column].astype(float)
        logger.info("Prepared target vector with %d samples", len(target))
        return target

    def split_xy(
        self,
        dataframe: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Return features and target from a preprocessed dataframe."""
        return self.prepare_features(dataframe), self.prepare_target(dataframe)

    @property
    def feature_names(self) -> list[str]:
        return list(self.NUMERIC_FEATURES)

    def build_input_record(self, payload: dict[str, Any]) -> pd.DataFrame:
        """Build a single-row feature frame from user input."""
        record = {
            "BHK": payload["bhk"],
            "Size": payload["size"],
            "Floor Level": payload.get("floor_level", 1),
            "Area Type": payload["area_type"],
            "City": payload["city"],
            "Furnishing Status": payload["furnishing_status"],
            "Tenant Preferred": payload["tenant_preferred"],
            "Bathroom": payload["bathroom"],
        }
        frame = pd.DataFrame([record])
        return self.mapper.transform(frame)[self.NUMERIC_FEATURES].astype(float)
