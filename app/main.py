"""FraudShield FastAPI serving app.

Endpoints: GET /health, POST /predict, POST /predict/batch,
GET /metrics (Prometheus text format, hand-rolled — no extra deps).
"""

import os
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import JSONResponse, PlainTextResponse  # noqa: E402

from app.schemas import BatchRequest, BatchResponse, Prediction, Transaction  # noqa: E402
from fraudshield.logger import get_logger  # noqa: E402
from fraudshield.pipeline.prediction_pipeline import PredictionPipeline  # noqa: E402

logger = get_logger("fraudshield.api")
app = FastAPI(title="FraudShield", version="0.1.0",
              description="Real-time fraud detection (synthetic-data demo).")
pipeline = PredictionPipeline()

_requests: Counter = Counter()
_decisions: Counter = Counter()
_latency_buckets = [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
_latency_counts: defaultdict = defaultdict(int)
_latency_sum = 0.0
_latency_total = 0


@app.middleware("http")
async def observability(request: Request, call_next):
    """Request-id, structured log, Prometheus counters/histogram."""
    global _latency_sum, _latency_total
    request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    _requests[(request.method, request.url.path, response.status_code)] += 1
    for bucket in _latency_buckets:
        if elapsed <= bucket:
            _latency_counts[bucket] += 1
    _latency_sum += elapsed
    _latency_total += 1
    response.headers["x-request-id"] = request_id
    logger.info("request_id=%s method=%s path=%s status=%d latency_ms=%.2f",
                request_id, request.method, request.url.path,
                response.status_code, elapsed * 1000)
    return response


@app.get("/health")
def health() -> dict:
    """Liveness + model availability."""
    if pipeline.artifacts_available:
        pipeline._load()
    return {"status": "ok", "model_available": pipeline.artifacts_available,
            "model": pipeline.model_name, "threshold": pipeline.threshold}


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction):
    """Score one transaction."""
    try:
        result = pipeline.predict([transaction.model_dump()])[0]
    except FileNotFoundError as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})
    _decisions[result["decision"]] += 1
    return result


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest):
    """Score a batch of transactions."""
    try:
        results = pipeline.predict(
            [t.model_dump() for t in batch.transactions])
    except FileNotFoundError as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})
    for result in results:
        _decisions[result["decision"]] += 1
    return {"predictions": results}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    """Prometheus exposition format."""
    lines = [
        "# HELP fraudshield_requests_total HTTP requests by method/path/status",
        "# TYPE fraudshield_requests_total counter",
    ]
    for (method, path, status), count in sorted(_requests.items()):
        lines.append(
            f'fraudshield_requests_total{{method="{method}",path="{path}",'
            f'status="{status}"}} {count}')
    lines += [
        "# HELP fraudshield_predictions_total Predictions by decision",
        "# TYPE fraudshield_predictions_total counter",
    ]
    for decision, count in sorted(_decisions.items()):
        lines.append(
            f'fraudshield_predictions_total{{decision="{decision}"}} {count}')
    lines += [
        "# HELP fraudshield_request_latency_seconds Request latency",
        "# TYPE fraudshield_request_latency_seconds histogram",
    ]
    for bucket in _latency_buckets:
        lines.append(
            f'fraudshield_request_latency_seconds_bucket{{le="{bucket}"}} '
            f"{_latency_counts[bucket]}")
    lines.append(
        f'fraudshield_request_latency_seconds_bucket{{le="+Inf"}} '
        f"{_latency_total}")
    lines.append(f"fraudshield_request_latency_seconds_sum {_latency_sum:.6f}")
    lines.append(f"fraudshield_request_latency_seconds_count {_latency_total}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
