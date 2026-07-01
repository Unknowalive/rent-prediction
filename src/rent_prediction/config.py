"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ProjectConfig:
    """Root configuration container."""

    project: dict[str, Any]
    paths: dict[str, Any]
    data: dict[str, Any]
    preprocessing: dict[str, Any]
    training: dict[str, Any]
    logging: dict[str, Any]
    config_path: Path = field(default_factory=Path)

    @property
    def random_state(self) -> int:
        return int(self.project["random_state"])

    @property
    def data_file_path(self) -> Path:
        return (
            Path(self.paths["data_dir"])
            / self.paths["raw_data_file"]
        )

    @property
    def models_dir(self) -> Path:
        return Path(self.paths["models_dir"])

    @property
    def logs_dir(self) -> Path:
        return Path(self.paths["logs_dir"])

    @property
    def reports_dir(self) -> Path:
        return Path(self.paths["reports_dir"])

    @property
    def best_model_path(self) -> Path:
        return self.models_dir / self.paths["best_model_file"]

    @property
    def preprocessor_path(self) -> Path:
        return self.models_dir / self.paths["preprocessor_file"]

    @property
    def metrics_path(self) -> Path:
        return self.reports_dir / self.paths["metrics_file"]

    @property
    def feature_importance_path(self) -> Path:
        return self.reports_dir / self.paths["feature_importance_plot"]

    @property
    def model_comparison_path(self) -> Path:
        return self.reports_dir / self.paths["model_comparison_plot"]


class ConfigLoader:
    """Load and validate YAML configuration files."""

    REQUIRED_SECTIONS = (
        "project",
        "paths",
        "data",
        "preprocessing",
        "training",
        "logging",
    )

    def __init__(self, config_path: str | Path | None = None) -> None:
        if config_path is None:
            config_path = (
                Path(__file__).resolve().parents[2]
                / "config"
                / "config.yaml"
            )
        self.config_path = Path(config_path)

    def load(self) -> ProjectConfig:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self.config_path}"
            )

        with open(self.config_path, encoding="utf-8") as handle:
            raw: dict[str, Any] = yaml.safe_load(handle)

        missing = [
            section for section in self.REQUIRED_SECTIONS
            if section not in raw
        ]
        if missing:
            raise ValueError(
                f"Missing required config sections: {missing}"
            )

        config = ProjectConfig(**raw, config_path=self.config_path)
        self._ensure_directories(config)
        return config

    @staticmethod
    def _ensure_directories(config: ProjectConfig) -> None:
        for directory in (
            config.models_dir,
            config.logs_dir,
            config.reports_dir,
            Path(config.paths["data_dir"]),
        ):
            directory.mkdir(parents=True, exist_ok=True)
