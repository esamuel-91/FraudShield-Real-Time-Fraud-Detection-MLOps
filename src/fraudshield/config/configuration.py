"""ConfigurationManager: YAML files -> typed entities."""

from pathlib import Path

from fraudshield.constants import CONFIG_PATH, PARAMS_PATH, ROOT_DIR, SCHEMA_PATH
from fraudshield.entity.config_entity import (
    DataIngestionConfig,
    DataValidationConfig,
    DriftDetectionConfig,
    FeatureEngineeringConfig,
    ModelEvaluationConfig,
    ModelTrainerConfig,
)
from fraudshield.utils.common import read_yaml


def _path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


class ConfigurationManager:
    """Load config/params/schema YAML and expose typed stage configs."""

    def __init__(
        self,
        config_path: Path = CONFIG_PATH,
        params_path: Path = PARAMS_PATH,
        schema_path: Path = SCHEMA_PATH,
    ) -> None:
        self.config = read_yaml(config_path)
        self.params = read_yaml(params_path)
        self.schema = read_yaml(schema_path)

    def get_data_ingestion_config(self) -> DataIngestionConfig:
        cfg, data = self.config["data_ingestion"], self.params["data"]
        return DataIngestionConfig(
            root_dir=_path(cfg["root_dir"]),
            raw_path=_path(cfg["raw_path"]),
            train_path=_path(cfg["train_path"]),
            val_path=_path(cfg["val_path"]),
            test_path=_path(cfg["test_path"]),
            n_transactions=int(data["n_transactions"]),
            fraud_rate=float(data["fraud_rate"]),
            seed=int(data["seed"]),
            test_size=float(data["test_size"]),
            val_size=float(data["val_size"]),
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        cfg = self.config["data_validation"]
        return DataValidationConfig(
            root_dir=_path(cfg["root_dir"]),
            status_path=_path(cfg["status_path"]),
            raw_columns=list(self.schema["raw_columns"]),
            target=self.schema["target"],
        )

    def get_feature_engineering_config(self) -> FeatureEngineeringConfig:
        cfg = self.config["feature_engineering"]
        return FeatureEngineeringConfig(
            root_dir=_path(cfg["root_dir"]),
            preprocessor_path=_path(cfg["preprocessor_path"]),
            numeric_features=list(self.schema["numeric_features"]),
            categorical_features=list(self.schema["categorical_features"]),
        )

    def get_model_trainer_config(self) -> ModelTrainerConfig:
        cfg = self.config["model_trainer"]
        return ModelTrainerConfig(
            root_dir=_path(cfg["root_dir"]),
            model_path=_path(cfg["model_path"]),
            report_path=_path(cfg["report_path"]),
            model_params=self.params["models"],
            seed=int(self.params["data"]["seed"]),
        )

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        cfg, training = self.config["model_evaluation"], self.params["training"]
        return ModelEvaluationConfig(
            root_dir=_path(cfg["root_dir"]),
            metrics_path=_path(cfg["metrics_path"]),
            model_card_path=_path(cfg["model_card_path"]),
            fn_cost=float(training["fn_cost"]),
            fp_cost=float(training["fp_cost"]),
            pr_auc_gate=float(training["pr_auc_gate"]),
        )

    def get_drift_detection_config(self) -> DriftDetectionConfig:
        cfg = self.config["drift_detection"]
        return DriftDetectionConfig(
            root_dir=_path(cfg["root_dir"]),
            report_path=_path(cfg["report_path"]),
            psi_threshold=float(self.params["drift"]["psi_threshold"]),
            numeric_features=list(self.schema["numeric_features"]),
        )
