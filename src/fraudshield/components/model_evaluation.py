"""Stage 5: cost-based threshold tuning + honest evaluation.

A missed fraud (false negative) costs far more than a false alarm, so
the decision threshold minimises expected cost on validation data
instead of defaulting to 0.5. Final metrics are reported once, on the
held-out test split.
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from fraudshield.entity.config_entity import ModelEvaluationConfig
from fraudshield.logger import get_logger
from fraudshield.utils.common import save_json

logger = get_logger(__name__)


def choose_threshold(y_true, y_proba, fn_cost: float = 50, fp_cost: float = 1):
    """Pick the threshold minimising fn_cost*FN + fp_cost*FP."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    best_threshold, best_cost = 0.5, float("inf")
    positives = int(y_true.sum())
    negatives = int(len(y_true) - positives)
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds, strict=False):
        tp = r * positives
        fn = positives - tp
        fp = tp * (1 - p) / p if p > 0 else negatives
        cost = fn_cost * fn + fp_cost * fp
        if cost < best_cost:
            best_cost, best_threshold = float(cost), float(t)
    metrics = classification_metrics(y_true, y_proba, best_threshold)
    metrics["cost"] = best_cost
    return best_threshold, metrics


def classification_metrics(y_true, y_proba, threshold: float) -> dict:
    """Precision/recall/F1/confusion matrix at a threshold."""
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


class ModelEvaluation:
    """Tune threshold on validation, evaluate once on test."""

    def __init__(self, config: ModelEvaluationConfig) -> None:
        self.config = config

    def evaluate(self, y_val, val_proba, y_test, test_proba,
                 best_model: str) -> dict:
        cfg = self.config
        threshold, val_metrics = choose_threshold(
            y_val, val_proba, cfg.fn_cost, cfg.fp_cost)
        test_metrics = classification_metrics(y_test, test_proba, threshold)
        metrics = {
            "best_model": best_model,
            "threshold": threshold,
            "fn_cost": cfg.fn_cost,
            "fp_cost": cfg.fp_cost,
            "test_pr_auc": float(average_precision_score(y_test, test_proba)),
            "test_roc_auc": float(roc_auc_score(y_test, test_proba)),
            "test_brier_score": float(brier_score_loss(y_test, test_proba)),
            "validation": val_metrics,
            "test": test_metrics,
            "test_rows": int(len(y_test)),
            "test_fraud_rate": float(np.mean(y_test)),
            "pr_auc_gate": cfg.pr_auc_gate,
            "gate_passed": bool(
                average_precision_score(y_test, test_proba) >= cfg.pr_auc_gate),
            "data_note": "Synthetic data; metrics do not estimate "
                         "performance on real payment traffic.",
        }
        cfg.root_dir.mkdir(parents=True, exist_ok=True)
        save_json(cfg.metrics_path, metrics)
        cfg.model_card_path.write_text(
            render_model_card(metrics), encoding="utf-8")
        logger.info("test PR-AUC=%.4f ROC-AUC=%.4f threshold=%.4f",
                    metrics["test_pr_auc"], metrics["test_roc_auc"], threshold)
        return metrics


def render_model_card(metrics: dict) -> str:
    """Render a model card from measured metrics (no invented numbers)."""
    test = metrics["test"]
    return f"""# FraudShield Model Card

- **Model:** {metrics['best_model']}
- **Decision threshold:** {metrics['threshold']:.4f}
  (cost-tuned, FN:FP = {metrics['fn_cost']:.0f}:{metrics['fp_cost']:.0f})
- **Test PR-AUC:** {metrics['test_pr_auc']:.4f}
- **Test ROC-AUC:** {metrics['test_roc_auc']:.4f}
- **Test precision / recall / F1:** {test['precision']:.4f} /
  {test['recall']:.4f} / {test['f1']:.4f}
- **Confusion matrix [[TN, FP], [FN, TP]]:** {test['confusion_matrix']}
- **Calibration (Brier):** {metrics['test_brier_score']:.4f}

## Intended use
Portfolio demonstration of an end-to-end MLOps fraud-detection system
trained on **synthetic** transactions. Not validated for, and must not
be used for, real payment decisions.

## Limitations
Synthetic fraud patterns are simpler and more separable than real fraud;
metrics are optimistic. No fairness audit is possible on synthetic data.
Retrain and re-validate on real, labelled, consented data before any
production use, with human review of blocked transactions.
"""
