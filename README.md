# FraudShield — Real-Time Fraud Detection with End-to-End MLOps

[![CI](https://github.com/esamuel-91/fraudshield/actions/workflows/ci.yml/badge.svg)](https://github.com/esamuel-91/fraudshield/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A production-shaped ML system that scores payment transactions for fraud
in real time: config-driven training pipeline, behavioural feature
engineering, cost-based threshold tuning, FastAPI serving, Prometheus
metrics, drift detection, Docker/Kubernetes deployment, and CI/CD.

> **Honesty note:** all training data is **synthetic** (seeded generator
> with injected fraud patterns, ~0.8% fraud). The metrics below are real
> measurements on that synthetic test set — they validate the system, not
> performance on real payment traffic. See [docs/data_card.md](docs/data_card.md).

## Results (held-out test set, 18,000 transactions, 0.86% fraud)

| Model | Validation PR-AUC |
|---|---:|
| **Logistic Regression (selected)** | **0.6597** |
| HistGradientBoosting | 0.6218 |
| Random Forest | 0.5600 |

Selected model on the untouched test split, at the cost-tuned threshold
**0.470** (a missed fraud is costed 50× a false alarm):

| Metric | Value |
|---|---:|
| PR-AUC (primary) | **0.6252** |
| ROC-AUC | 0.9768 |
| Precision | 0.117 |
| Recall | **0.922** |
| F1 | 0.208 |
| Confusion matrix [[TN, FP], [FN, TP]] | [[16774, 1072], [12, 142]] |
| Brier score (calibration) | 0.0427 |
| API latency p95 (in-process benchmark, n=200) | 8.98 ms |

Precision is deliberately traded for recall: with FN:FP cost 50:1 the
optimal operating point flags ~6% of transactions for review to catch
92% of fraud. Change `fn_cost`/`fp_cost` in `config/params.yaml` to move
along that trade-off — the threshold is re-tuned automatically.

## Architecture

```mermaid
flowchart LR
    subgraph Training
        G[Synthetic generator] --> I[Ingestion<br/>time-aware split]
        I --> V[Validation<br/>schema checks]
        V --> F[Feature engineering<br/>velocity + deviation]
        F --> T[Model comparison<br/>PR-AUC selection]
        T --> E[Evaluation<br/>cost-tuned threshold]
        E --> M[(Artifacts +<br/>metrics.json)]
        I --> D[Drift detection<br/>PSI]
    end
    subgraph Serving
        C[Client] -->|POST /predict| A[FastAPI]
        A --> P[Prediction pipeline<br/>shared feature code]
        M --> P
        A -->|/metrics| PR[Prometheus] --> GR[Grafana]
    end
    T -.->|guarded| ML[MLflow tracking]
```

Key design decisions:

- **Time-aware split** (train = earliest 70%, test = latest 15%):
  fraud models predict the future; random splits leak and flatter metrics.
- **PR-AUC for model selection**, not accuracy/ROC-AUC: at 0.8%
  positives, accuracy is meaningless and ROC-AUC is optimistic.
- **Cost-based threshold**: threshold minimises `50·FN + 1·FP` on
  validation data instead of defaulting to 0.5.
- **One feature implementation** (`add_features`) shared by training and
  serving — no train/serve skew.
- **Class imbalance** handled via `class_weight="balanced"`; XGBoost /
  LightGBM join the comparison automatically if installed.
- **MLflow tracking is guarded**: training never fails because a tracking
  server is down.

## Quickstart

```bash
git clone https://github.com/esamuel-91/fraudshield.git
cd fraudshield
make setup          # venv + dependencies
make train          # generate data, train, evaluate, drift-check
make test           # pytest (46 tests)
make serve          # FastAPI on http://localhost:8000
```

Or with Docker (trains the model at image build time):

```bash
docker build -t fraudshield .
docker run -p 8000:8000 fraudshield
# full stack: API + MLflow + Prometheus + Grafana
docker compose up --build
```

## API

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "amount": 2400, "hour": 3, "day_of_week": 2, "is_weekend": false,
  "merchant_category": "electronics", "device_type": "desktop",
  "country_mismatch": true, "transactions_last_1h": 6,
  "transactions_last_24h": 14, "amount_mean_24h": 55,
  "amount_std_24h": 30, "time_since_last_txn_min": 4,
  "account_age_days": 20
}'
```

```json
{
  "fraud_probability": 1.0,
  "decision": "fraud",
  "threshold": 0.4698,
  "top_features": [
    {"feature": "amount", "contribution": 7.884},
    {"feature": "transactions_last_1h", "contribution": 7.43}
  ],
  "explanation_method": "feature_importance_weighted"
}
```

Also: `POST /predict/batch`, `GET /health`, `GET /metrics`
(Prometheus), interactive docs at `/docs`. Explanations are
importance-weighted contributions, labelled honestly — not SHAP values.

## MLOps lifecycle

| Concern | Implementation |
|---|---|
| Config | `config/config.yaml` · `params.yaml` · `schema.yaml` → typed dataclasses |
| Data versioning | `dvc.yaml` pipeline stages |
| Experiment tracking | MLflow (guarded), `docker compose` service |
| Quality gate | Test PR-AUC must clear `pr_auc_gate` in params |
| Serving | FastAPI + Pydantic validation, request-id middleware |
| Monitoring | Prometheus counters/latency histogram, Grafana dashboard |
| Drift | PSI per feature, train vs current (`artifacts/drift_detection/`) |
| CI | GitHub Actions: Ruff + pytest + Docker build |
| CD | GHCR image publish on main |
| Deployment | Multi-stage non-root Docker, K8s manifests + HPA in `infra/k8s/` |
| Tests | 46 tests: features, drift, threshold, generator, API |

## Project structure

```
config/            config.yaml · params.yaml · schema.yaml
src/fraudshield/   constants · exception · logger · entity · config
                   data/generator.py (synthetic, seeded)
                   components/ ingestion · validation · features
                               trainer · evaluation · drift
                   pipeline/   training CLI · prediction · stages
app/               FastAPI app + Pydantic schemas
tests/             unit + API tests        scripts/  latency benchmark
monitoring/        Prometheus + Grafana    infra/k8s/ deployment · HPA
docs/              architecture · data card · model card
```

## Roadmap

- [ ] Train on a real labelled dataset (e.g. IEEE-CIS) behind the same pipeline
- [ ] SHAP explanations; probability calibration (isotonic/Platt)
- [ ] Streaming features (Kafka/Flink) instead of request-supplied velocity
- [ ] Shadow deployment + champion/challenger evaluation
- [ ] Alerting rules on drift PSI and fraud-rate anomalies

## Author

**Egglisten Samuel** — ML Engineer · [github.com/esamuel-91](https://github.com/esamuel-91)

## License

MIT — see [LICENSE](LICENSE).
