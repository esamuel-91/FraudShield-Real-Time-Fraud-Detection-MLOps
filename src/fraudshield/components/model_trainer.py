"""Stage 4: train and compare candidate models.

Selection metric is PR-AUC (average precision) on the validation split:
with ~0.8% positives, ROC-AUC and accuracy flatter weak models, while
PR-AUC reflects the precision/recall trade-off the business feels.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from fraudshield.entity.config_entity import ModelTrainerConfig
from fraudshield.logger import get_logger
from fraudshield.utils.common import save_json, save_object

logger = get_logger(__name__)


def candidate_models(params: dict, seed: int) -> dict:
    """Build candidate estimators; XGBoost/LightGBM if importable."""
    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced", random_state=seed,
            **params.get("logistic_regression", {})),
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample", random_state=seed,
            **params.get("random_forest", {})),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=seed,
            **params.get("hist_gradient_boosting", {})),
    }
    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=400, learning_rate=0.06, max_depth=6,
            scale_pos_weight=20, eval_metric="aucpr", random_state=seed)
    except ImportError:
        logger.info("xgboost not installed; skipping")
    try:
        from lightgbm import LGBMClassifier

        models["lightgbm"] = LGBMClassifier(
            n_estimators=400, learning_rate=0.06, class_weight="balanced",
            random_state=seed, verbose=-1)
    except ImportError:
        logger.info("lightgbm not installed; skipping")
    return models


class ModelTrainer:
    """Fit candidates, pick best validation PR-AUC, persist artifacts."""

    def __init__(self, config: ModelTrainerConfig) -> None:
        self.config = config

    def train(self, X_train, y_train, X_val, y_val, preprocessor) -> dict:  # noqa: N803
        results: dict[str, float] = {}
        fitted: dict[str, object] = {}
        for name, model in candidate_models(
            self.config.model_params, self.config.seed
        ).items():
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_val)[:, 1]
            score = float(average_precision_score(y_val, proba))
            results[name] = score
            fitted[name] = model
            logger.info("%s validation PR-AUC=%.4f", name, score)

        best_name = max(results, key=results.get)
        best_model = fitted[best_name]
        self.config.root_dir.mkdir(parents=True, exist_ok=True)
        save_object(self.config.model_path, best_model)
        report = {
            "best_model": best_name,
            "validation_pr_auc": results,
            "feature_names": list(getattr(preprocessor, "feature_names_", [])),
        }
        save_json(self.config.report_path, report)
        logger.info("best model: %s", best_name)
        return {"model": best_model, "report": report,
                "val_proba": best_model.predict_proba(X_val)[:, 1],
                "val_scores": np.asarray(y_val)}
