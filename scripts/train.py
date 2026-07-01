"""End-to-end training pipeline for house rent prediction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from rent_prediction.config import ConfigLoader
from rent_prediction.data.preprocessing import DataPreprocessor
from rent_prediction.features.engineering import FeatureEngineer
from rent_prediction.models.evaluator import ModelEvaluator
from rent_prediction.models.trainer import ModelTrainer
from rent_prediction.utils.logger import setup_logger
from rent_prediction.visualization.plots import Visualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train rent prediction models")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "config.yaml",
        help="Path to configuration YAML file",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ConfigLoader(args.config).load()
    logger = setup_logger(__name__, config, log_file="training.log")

    logger.info("Starting training pipeline")

    preprocessor = DataPreprocessor(config)
    dataframe = preprocessor.run()

    engineer = FeatureEngineer(config)
    features, target = engineer.split_xy(dataframe)

    trainer = ModelTrainer(config)
    best = trainer.train_all(features, target)

    comparison_df = trainer.get_comparison_dataframe()
    visualizer = Visualizer(config)
    visualizer.plot_model_comparison(comparison_df)
    visualizer.plot_feature_importance(best.estimator, engineer.feature_names)

    evaluator = ModelEvaluator(config)
    metrics = evaluator.evaluate(best.estimator, features, target)

    logger.info("Best model: %s", best.name)
    logger.info("Best params: %s", best.best_params)
    logger.info("Final metrics: %s", metrics.to_dict())
    logger.info("Training pipeline completed successfully")


if __name__ == "__main__":
    main()
