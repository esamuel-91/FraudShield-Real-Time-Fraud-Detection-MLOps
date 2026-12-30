"""Serving-side prediction: load artifacts once, score transactions.

Explanations are feature-importance based (global importance weighted by
the transaction's standardised feature values). They indicate which
signals pushed the score up; they are not SHAP values and are labelled
as such in the API response.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraudshield.config.configuration import ConfigurationManager
from fraudshield.logger import get_logger
from fraudshield.utils.common import load_object

logger = get_logger(__name__)


class PredictionPipeline:
    """Load model + preprocessor + threshold; score raw transactions."""

    def __init__(self) -> None:
        manager = ConfigurationManager()
        self.model_path = manager.get_model_trainer_config().model_path
        self.preprocessor_path = (
            manager.get_feature_engineering_config().preprocessor_path)
        self.metrics_path = manager.get_model_evaluation_config().metrics_path
        self._model = None
        self._preprocessor = None
        self.threshold = 0.5
        self.model_name = "unknown"

    @property
    def artifacts_available(self) -> bool:
        return self.model_path.exists() and self.preprocessor_path.exists()

    def _load(self) -> None:
        if self._model is None:
            if not self.artifacts_available:
                raise FileNotFoundError(
                    "Model artifacts missing; run the training pipeline.")
            self._model = load_object(self.model_path)
            self._preprocessor = load_object(self.preprocessor_path)
            if Path(self.metrics_path).exists():
                metrics = json.loads(
                    Path(self.metrics_path).read_text(encoding="utf-8"))
                self.threshold = float(metrics.get("threshold", 0.5))
                self.model_name = metrics.get("best_model", "unknown")

    def predict(self, transactions: list[dict]) -> list[dict]:
        """Score a list of raw transaction dicts."""
        self._load()
        frame = pd.DataFrame(transactions)
        features = self._preprocessor.transform(frame)
        probabilities = self._model.predict_proba(features)[:, 1]
        importances = self._importances(features.shape[1])
        names = getattr(self._preprocessor, "feature_names_", [])
        results = []
        for i, probability in enumerate(probabilities):
            contributions = np.abs(features[i]) * importances
            top_idx = np.argsort(contributions)[::-1][:3]
            top = [
                {"feature": names[j].split("__")[-1] if j < len(names)
                 else f"feature_{j}",
                 "contribution": round(float(contributions[j]), 4)}
                for j in top_idx if contributions[j] > 0
            ]
            results.append({
                "fraud_probability": round(float(probability), 6),
                "decision": "fraud" if probability >= self.threshold
                            else "legitimate",
                "threshold": self.threshold,
                "top_features": top,
                "explanation_method": "feature_importance_weighted",
            })
        return results

    def _importances(self, n_features: int) -> np.ndarray:
        model = self._model
        if hasattr(model, "feature_importances_"):
            return np.asarray(model.feature_importances_, dtype=float)
        if hasattr(model, "coef_"):
            return np.abs(np.asarray(model.coef_[0], dtype=float))
        return np.ones(n_features)
