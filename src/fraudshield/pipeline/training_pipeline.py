"""End-to-end training pipeline CLI.

Usage:
    PYTHONPATH=src python -m fraudshield.pipeline.training_pipeline
    PYTHONPATH=src python -m fraudshield.pipeline.training_pipeline \
        --stage train
"""

import argparse

import pandas as pd

from fraudshield.components.data_ingestion import DataIngestion
from fraudshield.components.data_validation import DataValidation
from fraudshield.components.drift_detection import DriftDetection
from fraudshield.components.feature_engineering import FeatureEngineer
from fraudshield.components.model_evaluation import ModelEvaluation
from fraudshield.components.model_trainer import ModelTrainer
from fraudshield.config.configuration import ConfigurationManager
from fraudshield.logger import get_logger
from fraudshield.utils.common import save_object
from fraudshield.utils.mlflow_utils import log_run

logger = get_logger(__name__)
STAGES = ["ingest", "validate", "features", "train", "evaluate", "drift"]


def run_pipeline(stage: str = "all") -> dict:
    """Run the full pipeline (or stop after ``stage``); return metrics."""
    manager = ConfigurationManager()
    ingestion_cfg = manager.get_data_ingestion_config()

    train_path, val_path, test_path = DataIngestion(ingestion_cfg).run()
    if stage == "ingest":
        return {}
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)

    DataValidation(manager.get_data_validation_config()).validate(
        {"train": train, "val": val, "test": test})
    if stage == "validate":
        return {}

    feature_cfg = manager.get_feature_engineering_config()
    engineer = FeatureEngineer(
        feature_cfg.numeric_features, feature_cfg.categorical_features)
    X_train = engineer.fit_transform(train)  # noqa: N806
    X_val = engineer.transform(val)  # noqa: N806
    X_test = engineer.transform(test)  # noqa: N806
    feature_cfg.root_dir.mkdir(parents=True, exist_ok=True)
    save_object(feature_cfg.preprocessor_path, engineer)
    if stage == "features":
        return {}

    trainer_cfg = manager.get_model_trainer_config()
    trained = ModelTrainer(trainer_cfg).train(
        X_train, train["is_fraud"], X_val, val["is_fraud"], engineer)
    if stage == "train":
        return trained["report"]

    model = trained["model"]
    evaluation_cfg = manager.get_model_evaluation_config()
    metrics = ModelEvaluation(evaluation_cfg).evaluate(
        val["is_fraud"], trained["val_proba"],
        test["is_fraud"], model.predict_proba(X_test)[:, 1],
        trained["report"]["best_model"])
    if stage == "evaluate":
        return metrics

    DriftDetection(manager.get_drift_detection_config()).run(train, test)

    log_run(
        params={"best_model": metrics["best_model"],
                "n_transactions": ingestion_cfg.n_transactions,
                "seed": ingestion_cfg.seed},
        metrics={"test_pr_auc": metrics["test_pr_auc"],
                 "test_roc_auc": metrics["test_roc_auc"],
                 "threshold": metrics["threshold"]},
        artifacts=[str(evaluation_cfg.metrics_path),
                   str(evaluation_cfg.model_card_path)],
    )
    logger.info("pipeline complete: %s", metrics["best_model"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="FraudShield training")
    parser.add_argument("--stage", choices=["all", *STAGES], default="all")
    args = parser.parse_args()
    run_pipeline(args.stage)


if __name__ == "__main__":
    main()
