"""Pipeline stage: ingest (delegates to the training pipeline)."""

from fraudshield.pipeline.training_pipeline import run_pipeline

if __name__ == "__main__":
    run_pipeline("ingest")
