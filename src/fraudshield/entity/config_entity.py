"""Typed configuration entities (frozen dataclasses)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    raw_path: Path
    train_path: Path
    val_path: Path
    test_path: Path
    n_transactions: int
    fraud_rate: float
    seed: int
    test_size: float
    val_size: float


@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: Path
    status_path: Path
    raw_columns: list[str]
    target: str


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    root_dir: Path
    preprocessor_path: Path
    numeric_features: list[str]
    categorical_features: list[str]


@dataclass(frozen=True)
class ModelTrainerConfig:
    root_dir: Path
    model_path: Path
    report_path: Path
    model_params: dict[str, Any]
    seed: int


@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: Path
    metrics_path: Path
    model_card_path: Path
    fn_cost: float
    fp_cost: float
    pr_auc_gate: float


@dataclass(frozen=True)
class DriftDetectionConfig:
    root_dir: Path
    report_path: Path
    psi_threshold: float
    numeric_features: list[str]
