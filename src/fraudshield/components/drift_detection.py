"""Drift detection via Population Stability Index (PSI).

PSI < 0.10: no significant shift; 0.10-0.20: moderate; > 0.20: major
shift — investigate / retrain. Thresholds are industry conventions,
not guarantees.
"""

import numpy as np
import pandas as pd

from fraudshield.entity.config_entity import DriftDetectionConfig
from fraudshield.logger import get_logger
from fraudshield.utils.common import save_json

logger = get_logger(__name__)


def population_stability_index(expected, actual, bins: int = 10) -> float:
    """PSI of ``actual`` against the ``expected`` reference distribution."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    exp_pct = np.histogram(expected, bins=edges)[0] / len(expected)
    act_pct = np.histogram(actual, bins=edges)[0] / len(actual)
    exp_pct = np.clip(exp_pct, 1e-4, None)
    act_pct = np.clip(act_pct, 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def drift_report(reference_df: pd.DataFrame, current_df: pd.DataFrame,
                 columns: list[str], psi_threshold: float = 0.20) -> dict:
    """Per-column PSI and drift flag."""
    report = {}
    for column in columns:
        psi = population_stability_index(
            reference_df[column], current_df[column])
        report[column] = {"psi": psi, "drifted": bool(psi > psi_threshold)}
    return report


class DriftDetection:
    """Compare test (current) against train (reference) distributions."""

    def __init__(self, config: DriftDetectionConfig) -> None:
        self.config = config

    def run(self, reference: pd.DataFrame, current: pd.DataFrame) -> dict:
        from fraudshield.components.feature_engineering import add_features

        columns = [c for c in self.config.numeric_features
                   if c in reference.columns or c in
                   ("amount_log", "amount_zscore_user", "velocity_ratio",
                    "is_night")]
        report = drift_report(
            add_features(reference), add_features(current), columns,
            self.config.psi_threshold)
        drifted = [c for c, v in report.items() if v["drifted"]]
        result = {"psi_threshold": self.config.psi_threshold,
                  "drifted_features": drifted, "features": report}
        self.config.root_dir.mkdir(parents=True, exist_ok=True)
        save_json(self.config.report_path, result)
        logger.info("drifted features: %s", drifted or "none")
        return result
