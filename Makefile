# FraudShield — developer shortcuts. Run `make help` for the list.

PYTHON ?= python
HOST   ?= 0.0.0.0
PORT   ?= 8000
IMAGE  ?= fraudshield:latest

.PHONY: help setup train test lint format serve docker-build docker-up docker-down benchmark clean

help:
	@echo "setup         Install the project and dev dependencies (uv if available, else pip)"
	@echo "train         Train the model (writes artifacts/)"
	@echo "test          Run the test suite"
	@echo "lint          Ruff check (no fixes)"
	@echo "format        Ruff format + autofix"
	@echo "serve         Run the API locally with uvicorn on $(HOST):$(PORT)"
	@echo "docker-build  Build the Docker image ($(IMAGE)); trains the model at build time"
	@echo "docker-up     Start api + mlflow + prometheus + grafana via docker compose"
	@echo "docker-down   Stop the docker compose stack"
	@echo "benchmark     Quick latency smoke check against a running API on :$(PORT)"
	@echo "clean         Remove caches and build artefacts (keeps artifacts/ and data/)"

setup:
	@if command -v uv >/dev/null 2>&1; then \
		uv sync --all-extras; \
	else \
		$(PYTHON) -m pip install --upgrade pip && $(PYTHON) -m pip install -e ".[dev]"; \
	fi

train:
	PYTHONPATH=src $(PYTHON) -m fraudshield.pipeline.training_pipeline

test:
	$(PYTHON) -m pytest

lint:
	ruff check src app tests
	ruff format --check src app tests

format:
	ruff check --fix src app tests
	ruff format src app tests

serve:
	PYTHONPATH=src uvicorn app.main:app --host $(HOST) --port $(PORT) --reload

docker-build:
	docker build -t $(IMAGE) .

docker-up:
	docker compose up --build -d
	@echo "API http://localhost:8000  MLflow http://localhost:5000  Prometheus http://localhost:9090  Grafana http://localhost:3000"

docker-down:
	docker compose down

# Lightweight smoke benchmark: no extra tooling required. For real load
# testing use e.g. `hey -n 1000 -c 20 -m POST -H 'Content-Type: application/json' -d @payload.json http://localhost:$(PORT)/predict`.
benchmark:
	$(PYTHON) scripts/benchmark_latency.py --n 200

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name .pytest_cache -prune -exec rm -rf {} +
	find . -type d -name .ruff_cache -prune -exec rm -rf {} +
	rm -rf build dist *.egg-info src/*.egg-info htmlcov .coverage
