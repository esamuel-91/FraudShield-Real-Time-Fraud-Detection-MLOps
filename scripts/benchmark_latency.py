#!/usr/bin/env python3
"""Benchmark FraudShield ``POST /predict`` latency.

Examples:
    # In-process (FastAPI TestClient, no server needed):
    python scripts/benchmark_latency.py --n 200

    # Against a running server:
    python scripts/benchmark_latency.py --url http://localhost:8000 --n 500

    # With concurrent workers:
    python scripts/benchmark_latency.py --url http://localhost:8000 \
        --n 500 --concurrency 10

Prints mean / p50 / p95 / p99 latency in milliseconds plus throughput.
Uses httpx when available for HTTP mode and falls back to urllib.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

SAMPLE_TRANSACTION = {
    "amount": 45.0,
    "hour": 14,
    "day_of_week": 2,
    "is_weekend": False,
    "merchant_category": "electronics",
    "device_type": "mobile",
    "country_mismatch": False,
    "transactions_last_1h": 0,
    "transactions_last_24h": 3,
    "amount_mean_24h": 50.0,
    "amount_std_24h": 20.0,
    "time_since_last_txn_min": 180.0,
    "account_age_days": 720,
}


def percentile(sorted_values: list[float], pct: float) -> float:
    """Nearest-rank percentile of an already-sorted list."""
    if not sorted_values:
        return float("nan")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = rank - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def predict_url(base_url: str) -> str:
    base_url = base_url.rstrip("/")
    if base_url.endswith("/predict"):
        return base_url
    return f"{base_url}/predict"


def make_http_caller(url: str, timeout: float):
    """Return a callable that POSTs the sample transaction once."""
    try:
        import httpx
    except ImportError:
        httpx = None

    if httpx is not None:
        # One client per thread: httpx clients are not shared across the
        # worker threads here, so build lazily inside each call via a
        # thread-local client.
        import threading

        local = threading.local()

        def call_with_httpx() -> None:
            client = getattr(local, "client", None)
            if client is None:
                client = httpx.Client(timeout=timeout)
                local.client = client
            response = client.post(url, json=SAMPLE_TRANSACTION)
            response.raise_for_status()

        return call_with_httpx

    body = json.dumps(SAMPLE_TRANSACTION).encode("utf-8")

    def call_with_urllib() -> None:
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}")
            response.read()

    return call_with_urllib


def make_testclient_caller(train_if_missing: bool):
    """Return a callable that POSTs via an in-process TestClient."""
    model_path = REPO_ROOT / "artifacts" / "model.joblib"
    if train_if_missing and not model_path.exists():
        print(f"No model at {model_path}; training a pipeline first...")
        from fraudshield.pipeline.training_pipeline import run_pipeline

        run_pipeline()

    import threading

    from fastapi.testclient import TestClient

    from app.main import app

    local = threading.local()

    def call_with_testclient() -> None:
        client = getattr(local, "client", None)
        if client is None:
            client = TestClient(app)
            local.client = client
        response = client.post("/predict", json=SAMPLE_TRANSACTION)
        if response.status_code != 200:
            raise RuntimeError(
                f"HTTP {response.status_code}: {response.text[:200]}"
            )

    return call_with_testclient


def run_benchmark(call, n: int, concurrency: int, warmup: int):
    """Run warmup + n timed calls; return (latencies_ms, errors, wall_s)."""
    for _ in range(warmup):
        call()

    latencies_ms: list[float] = []
    errors = 0

    def timed_call() -> float | None:
        start = time.perf_counter()
        try:
            call()
        except Exception:
            return None
        return (time.perf_counter() - start) * 1000.0

    wall_start = time.perf_counter()
    if concurrency <= 1:
        results = [timed_call() for _ in range(n)]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            results = list(executor.map(lambda _: timed_call(), range(n)))
    wall_seconds = time.perf_counter() - wall_start

    for result in results:
        if result is None:
            errors += 1
        else:
            latencies_ms.append(result)
    return latencies_ms, errors, wall_seconds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url",
        default=None,
        help="Base URL of a running server (e.g. http://localhost:8000). "
        "If omitted, benchmark in-process via FastAPI TestClient.",
    )
    parser.add_argument("--n", type=int, default=200, help="Number of requests.")
    parser.add_argument(
        "--concurrency", type=int, default=1, help="Concurrent workers."
    )
    parser.add_argument(
        "--warmup", type=int, default=5, help="Warmup requests (not timed)."
    )
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="Per-request timeout (s)."
    )
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="In-process mode: do not train a model if the artifact is missing.",
    )
    args = parser.parse_args(argv)

    if args.n <= 0:
        parser.error("--n must be positive")
    if args.concurrency <= 0:
        parser.error("--concurrency must be positive")

    if args.url:
        mode = f"HTTP {predict_url(args.url)}"
        call = make_http_caller(predict_url(args.url), args.timeout)
    else:
        mode = "in-process TestClient"
        call = make_testclient_caller(train_if_missing=not args.no_train)

    print(
        f"Benchmarking POST /predict ({mode}): "
        f"n={args.n}, concurrency={args.concurrency}, warmup={args.warmup}"
    )
    try:
        latencies_ms, errors, wall_seconds = run_benchmark(
            call, n=args.n, concurrency=args.concurrency, warmup=args.warmup
        )
    except Exception as exc:  # warmup failure: nothing sensible to report
        print(f"Benchmark failed during warmup: {exc}", file=sys.stderr)
        return 1

    if not latencies_ms:
        print(f"All {args.n} requests failed.", file=sys.stderr)
        return 1

    ordered = sorted(latencies_ms)
    mean_ms = sum(ordered) / len(ordered)
    throughput = len(latencies_ms) / wall_seconds if wall_seconds > 0 else 0.0

    print(f"  successful requests : {len(latencies_ms)} (errors: {errors})")
    print(f"  mean latency        : {mean_ms:.2f} ms")
    print(f"  p50 latency         : {percentile(ordered, 50):.2f} ms")
    print(f"  p95 latency         : {percentile(ordered, 95):.2f} ms")
    print(f"  p99 latency         : {percentile(ordered, 99):.2f} ms")
    print(f"  min / max latency   : {ordered[0]:.2f} / {ordered[-1]:.2f} ms")
    print(f"  throughput          : {throughput:.1f} req/s")
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
