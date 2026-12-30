# syntax=docker/dockerfile:1
# FraudShield — multi-stage image.
# The model is trained at build time so the runtime image is self-contained:
# artifacts/model.joblib, artifacts/preprocessor.joblib and
# artifacts/model_evaluation/metrics.json ship inside the image.

# ---------------------------------------------------------------------------
# Stage 1: builder — install dependencies into a venv and train the model
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN python -m venv /opt/venv \
    && pip install --upgrade pip

# Project metadata first (better layer caching), then source.
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY config ./config

# Install the fraudshield package and its runtime dependencies.
RUN pip install .

# Train at build time via the documented training CLI.
# Produces artifacts/ (model.joblib, preprocessor.joblib,
# model_evaluation/metrics.json).
RUN PYTHONPATH=src python -m fraudshield.pipeline.training_pipeline

# ---------------------------------------------------------------------------
# Stage 2: runtime — slim, non-root, only what serving needs
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    MODEL_PATH=/app/artifacts/model.joblib \
    PREPROCESSOR_PATH=/app/artifacts/preprocessor.joblib

# Non-root user (uid/gid match infra/k8s/deployment.yaml securityContext).
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --no-create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=appuser:appgroup /app/src ./src
COPY --from=builder --chown=appuser:appgroup /app/app ./app
COPY --from=builder --chown=appuser:appgroup /app/config ./config
COPY --from=builder --chown=appuser:appgroup /app/artifacts ./artifacts

USER appuser

EXPOSE 8000

# python:3.11-slim has no curl/wget, so probe /health with the stdlib.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
