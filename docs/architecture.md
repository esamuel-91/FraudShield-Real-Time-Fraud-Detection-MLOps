# FraudShield — Architecture

FraudShield is a real-time fraud-detection service built as an end-to-end
MLOps project: synthetic transaction data (~0.8% fraud) is generated,
validated, featurised and used to train a classifier; the trained model is
served behind a FastAPI API with Prometheus metrics, Grafana dashboards,
MLflow experiment tracking, DVC pipeline versioning, Docker packaging,
Kubernetes manifests and GitHub Actions CI/CD.

> **Scope note:** the data is synthetic (see [data_card.md](data_card.md)).
> This system demonstrates MLOps engineering; it is **not** a production
> fraud system and must not be used for real payment decisions.

## Components

| Component | Where | Responsibility |
| --- | --- | --- |
| Training pipeline | `src/fraudshield/pipeline/training_pipeline.py` | Generate/ingest → validate → feature-engineer → train → evaluate. CLI: `PYTHONPATH=src python -m fraudshield.pipeline.training_pipeline` (optional `--stage <name>` for a single stage). |
| Package | `src/fraudshield/` (Python ≥ 3.11) | Data generation, validation, feature engineering, model training/evaluation, configuration. |
| Configuration | `config/` | Pipeline/model/serving settings, read by both training and serving so they cannot silently drift apart. |
| API | `app/main.py` (`app`) | FastAPI service: `POST /predict`, `POST /predict/batch`, `GET /health`, `GET /metrics` (Prometheus format). |
| Artifacts | `artifacts/` | `model.joblib`, `preprocessor.joblib`, `model_evaluation/metrics.json`. Baked into the Docker image at build time. |
| Experiment tracking | MLflow server (compose service, port 5000) | Training runs, parameters, metrics and model versions. Not on the request path. |
| Metrics | Prometheus (port 9090) | Scrapes the API's `GET /metrics` every 10s (`monitoring/prometheus.yml`). |
| Dashboards | Grafana (port 3000) | Provisioned Prometheus datasource + FraudShield dashboard (`monitoring/grafana/`): request rate, latency, predicted-fraud rate. |
| Pipeline versioning | `dvc.yaml` | Stage graph (generate_data → validate → features → train → evaluate) with deps/outs; `metrics.json` tracked as a DVC metric. |
| Packaging | `Dockerfile`, `docker-compose.yml` | Multi-stage `python:3.11-slim` image, non-root user, model trained at build time, uvicorn on port 8000. Compose runs api + mlflow + prometheus + grafana. |
| Orchestration | `infra/k8s/` | Deployment (2 replicas, `/health` probes, resource limits), Service, HPA (2–10 replicas), ConfigMap — all in namespace `fraudshield`. |
| CI/CD | `.github/workflows/ci.yml`, `cd.yml` | CI on push/PR to `main`: uv setup, ruff, pytest, Docker build. CD on `main`: build + push `ghcr.io/esamuel-91/fraudshield` tagged `latest` and commit sha. |

## System diagram

```mermaid
flowchart LR
    subgraph Training["Training (offline / image build)"]
        GEN["Synthetic data<br/>generator (~0.8% fraud)"] --> VAL["Validate<br/>(schema & quality checks)"]
        VAL --> FEAT["Feature engineering<br/>+ preprocessor fit"]
        FEAT --> TRAIN["Train classifier"]
        TRAIN --> EVAL["Evaluate<br/>metrics.json"]
        TRAIN -.-> MLFLOW["MLflow<br/>tracking server"]
        EVAL -.-> MLFLOW
    end

    subgraph Artifacts["artifacts/"]
        MODEL["model.joblib"]
        PRE["preprocessor.joblib"]
        METRICS["model_evaluation/metrics.json"]
    end

    TRAIN --> MODEL
    FEAT --> PRE
    EVAL --> METRICS

    subgraph Serving["Serving (online)"]
        CLIENT["Client"] -->|"POST /predict<br/>POST /predict/batch"| API["FastAPI app<br/>app/main.py :8000"]
        API --> PRE2["preprocessor.joblib"]
        PRE2 --> MODEL2["model.joblib"]
        MODEL2 -->|"fraud probability<br/>+ decision"| API
    end

    MODEL -.->|"baked into image"| MODEL2
    PRE -.->|"baked into image"| PRE2

    subgraph Observability["Observability"]
        PROM["Prometheus :9090"] -->|"scrape GET /metrics"| API
        GRAF["Grafana :3000"] --> PROM
    end
```

## Data flow

### Training flow

1. **Generate / ingest** — synthetic transactions are generated with a
   ~0.8% fraud rate and the raw schema documented in
   [data_card.md](data_card.md) (`artifacts/data_ingestion/raw.csv` in the DVC
   graph).
2. **Validate** — schema, type, range and missing-value checks; invalid
   data fails the pipeline loudly instead of training a quietly broken
   model.
3. **Features** — feature engineering plus fitting the preprocessor
   (encoding/scaling) on the training split only, then persisting it to
   `artifacts/preprocessor.joblib`. Train/test splits are written under
   `artifacts/data_ingestion/`.
4. **Train** — the classifier is trained and persisted to
   `artifacts/model.joblib`; run parameters and metrics are logged to
   MLflow when a tracking URI is configured.
5. **Evaluate** — held-out metrics are written to
   `artifacts/model_evaluation/metrics.json` (the single source of truth
   for numbers quoted in [model_card.md](model_card.md)).

The same flow runs three ways, always through the one CLI so behaviour
cannot diverge:

- locally: `make train` / `PYTHONPATH=src python -m fraudshield.pipeline.training_pipeline`
- stage-by-stage under DVC: `dvc repro` (each stage passes `--stage <name>`)
- at image build time: the `Dockerfile` builder stage runs the CLI, so
  every image ships with the model it was built from.

### Serving flow

1. Client sends a transaction to `POST /predict` (single) or
   `POST /predict/batch` (many).
2. The API validates the payload against its request schema — malformed
   input is rejected with a 4xx before it reaches the model.
3. The persisted preprocessor transforms the transaction exactly as in
   training (same fitted encoders/scalers, loaded from
   `artifacts/preprocessor.joblib`).
4. The model (`artifacts/model.joblib`) returns a fraud probability; the
   configured decision threshold converts it into a fraud/legitimate
   decision (see the threshold rationale in
   [model_card.md](model_card.md)).
5. The response carries the probability and decision; counters/histograms
   are updated for `/metrics`.

`GET /health` is a liveness/readiness probe target (Docker `HEALTHCHECK`,
compose healthcheck, Kubernetes probes). It must stay cheap and must not
depend on MLflow, Prometheus or any other external service.

## Serving

- **Runtime:** uvicorn serving `app.main:app` on port 8000, inside a
  multi-stage `python:3.11-slim` image running as non-root uid 10001.
- **Model loading:** artifacts are loaded from `artifacts/model.joblib`
  and `artifacts/preprocessor.joblib` (paths from `config/config.yaml`).
  Because the model is trained at image build time, a given image tag is
  an immutable bundle of code + preprocessor + model + metrics — rolling
  back is redeploying the previous tag.
- **Statelessness:** the API keeps no per-request state on disk
  (read-only root filesystem in Kubernetes, `/tmp` emptyDir only), so any
  replica can serve any request.
- **Batch endpoint:** `POST /predict/batch` amortises per-request overhead
  for backfills/scoring jobs; single-transaction latency is the design
  point for `POST /predict`.

## Monitoring

The API exposes Prometheus-format metrics at `GET /metrics`. The
`fraudshield_*` series the dashboard is built on:

| Metric | Type | Meaning |
| --- | --- | --- |
| `fraudshield_requests_total` | counter (labels: path, status) | Requests served, by endpoint and status code. |
| `fraudshield_request_latency_seconds` | histogram | Request latency; p50/p95/p99 derived with `histogram_quantile`. |
| `fraudshield_predictions_total` | counter | Predictions made (single + batch items). |
| `fraudshield_predictions_total{decision="fraud"}` | counter | Predictions flagged as fraud at the decision threshold. |
| `fraudshield_predictions_total` | counter (label: decision) | Predictions by decision; fraud share is an early drift signal. |

Prometheus scrapes `api:8000/metrics` every 10s
(`monitoring/prometheus.yml`). Grafana is provisioned from
`monitoring/grafana/` with the Prometheus datasource and the FraudShield
dashboard (request rate, latency quantiles, predicted-fraud rate,
predictions/s, API up, 5xx rate, mean predicted score).

What to watch, and why:

- **Predicted-fraud rate** — on synthetic data the base rate is ~0.8%. A
  sustained move away from the training base rate at constant traffic
  mix signals data drift, a feature-pipeline bug, or a threshold/config
  change — investigate before trusting the model.
- **Mean predicted score** — drifts earlier than the thresholded fraud
  rate; a leading indicator of input drift.
- **Latency p95/p99** — fraud scoring sits in a payment path in real
  systems; tail latency, not the mean, is what breaches SLAs.
- **5xx rate / `up`** — basic availability; alert on scrape failure, not
  just on errors.

Model-quality monitoring (drift tests, delayed-label performance) is out
of scope for this synthetic project; in a real system, confirmed-fraud
labels arrive days–weeks late, so proxy metrics above are the early
warning layer and label-based evaluation is the slow, authoritative one.

## Scaling

- **Horizontal:** the API is stateless; scale replicas. Kubernetes HPA
  (`infra/k8s/hpa.yaml`) scales 2 → 10 replicas on CPU (70%) / memory
  (80%) utilisation. Resource requests/limits (250m/512Mi → 1000m/1Gi)
  keep scheduling and HPA maths meaningful.
- **Vertical:** raise limits if the model grows; watch memory first —
  the model + preprocessor are resident in every replica.
- **Batch vs single:** bulk scoring should use `/predict/batch` rather
  than many single calls.
- **Bottlenecks to expect:** CPU-bound inference (tree ensembles /
  preprocessing), Python GIL per uvicorn worker — prefer more replicas
  (or workers) over threads. MLflow, Prometheus and Grafana are
  single-instance in compose and are not on the request path; they do
  not need to scale with prediction traffic.
- **Kubernetes apply order:** `kubectl create namespace fraudshield`
  (manifests assume the namespace exists), then
  `kubectl apply -f infra/k8s/`. Pin the image to a sha tag/digest
  published by CD rather than `:latest` for real deployments.

## Failure modes

| Failure | Symptom | Behaviour / mitigation |
| --- | --- | --- |
| Model/preprocessor artifact missing or corrupt | API fails to start or `/health` never passes | Fail fast at startup; the image trains artifacts at build time, so a broken training run fails the build, not production. Roll back to the previous image tag. |
| Training data invalid (schema/range violation) | Pipeline errors in the validate stage | Pipeline stops before training; no new artifact is produced. Fix generator/config and re-run. |
| Malformed prediction payload | 4xx from request validation | Rejected before inference; counted in `fraudshield_requests_total` by status. Never silently coerced into a score. |
| Feature drift / distribution shift | Fraud rate and mean score panels move away from baseline | Alert on sustained deviation; retrain on fresh data and compare `metrics.json` before promoting. On synthetic data this is a drill, not an incident. |
| MLflow unavailable | Training runs cannot log; serving unaffected | Serving never calls MLflow. Training should log a warning and still write local artifacts, or fail explicitly if tracking is required — never half-write artifacts. |
| Prometheus/Grafana down | No metrics/dashboards; API unaffected | Observability is a sidecar concern. Alert on `up{job="fraudshield-api"} == 0` from an external vantage point so a dead monitoring stack is itself visible. |
| Replica OOM / CPU saturation | Latency p99 rises, probes may fail, HPA scales out | Memory limits + HPA; if saturation persists at max replicas, the model/preprocessor is too heavy for the limits — raise limits or slim the model. |
| Bad model promoted (worse metrics) | Fraud rate / score distribution jumps after deploy | Every image carries its own `metrics.json`; compare before/after, roll back by redeploying the previous sha-tagged image. |
| Threshold misconfiguration | Fraud rate collapses to ~0 or explodes | Threshold lives in `config/` with the rest of serving config; changes go through code review + CI like any code change, and the fraud-rate panel makes the effect immediately visible. |

## Security notes

- Non-root container user, dropped capabilities, read-only root
  filesystem, `allowPrivilegeEscalation: false` in Kubernetes.
- Grafana admin credentials come from environment variables
  (`GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD`); the compose defaults
  (`admin`/`admin`) are for local use only — override them anywhere else.
- No secrets are baked into the image; CD authenticates to GHCR with the
  workflow `GITHUB_TOKEN` (`packages: write`).
- The API has no authentication in this project scope — do not expose it
  publicly as-is.
