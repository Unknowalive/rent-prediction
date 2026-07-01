"""Pytest fixtures for rent prediction tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from rent_prediction.config import ConfigLoader, ProjectConfig


@pytest.fixture(scope="session")
def config() -> ProjectConfig:
    return ConfigLoader(PROJECT_ROOT / "config" / "config.yaml").load()


@pytest.fixture(scope="session")
def sample_dataframe(config: ProjectConfig) -> pd.DataFrame:
    rows = []
    for index in range(50):
        rows.append(
            {
                "Posted On": "2022-05-18",
                "BHK": 2 + (index % 3),
                "Rent": 15000 + index * 500,
                "Size": 800 + index * 10,
                "Floor": f"{1 + index % 3} out of 5",
                "Area Type": ["Super Area", "Carpet Area", "Built Area"][index % 3],
                "Area Locality": "Sample Locality",
                "City": ["Mumbai", "Delhi", "Bangalore"][index % 3],
                "Furnishing Status": ["Unfurnished", "Semi-Furnished", "Furnished"][index % 3],
                "Tenant Preferred": ["Bachelors/Family", "Bachelors", "Family"][index % 3],
                "Bathroom": 1 + index % 2,
                "Point of Contact": "Contact Owner",
            }
        )
    return pd.DataFrame(rows)
