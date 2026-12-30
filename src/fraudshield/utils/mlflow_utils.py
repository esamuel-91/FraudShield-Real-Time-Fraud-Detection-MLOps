"""MLflow tracking, guarded so training never depends on a server."""

import os

from fraudshield.logger import get_logger

logger = get_logger(__name__)


def log_run(params: dict, metrics: dict, artifacts: list[str]) -> None:
    """Log params/metrics/artifacts to MLflow if available; never raise."""
    try:
        import mlflow

        uri = os.getenv("MLFLOW_TRACKING_URI")
        if uri:
            mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT", "fraudshield"))
        with mlflow.start_run():
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metrics(
                {k: float(v) for k, v in metrics.items()
                 if isinstance(v, (int, float))})
            for artifact in artifacts:
                if os.path.exists(artifact):
                    mlflow.log_artifact(artifact)
        logger.info("logged run to MLflow")
    except Exception as exc:  # tracking must not break training
        logger.warning("MLflow logging skipped: %s", exc)
