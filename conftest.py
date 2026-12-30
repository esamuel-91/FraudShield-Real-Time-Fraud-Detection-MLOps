"""Shared pytest configuration and fixtures for FraudShield.

This file lives at the repository root so pytest loads it before collecting
tests. It makes both the repository root (for ``app.main``) and ``src/``
(for the ``fraudshield`` package) importable without requiring an install.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"

for _path in (REPO_ROOT, SRC_DIR):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)


@pytest.fixture(scope="session")
def trained_artifacts() -> Path:
    """Ensure a trained model artifact exists before API tests run.

    Unit tests do not depend on this fixture and stay independent of
    training. If ``artifacts/model.joblib`` is missing, the training
    pipeline is run once for the whole session; if that raises, API
    tests fail loudly rather than silently skipping.
    """
    model_path = REPO_ROOT / "artifacts" / "model.joblib"
    if not model_path.exists():
        from fraudshield.pipeline.training_pipeline import run_pipeline

        run_pipeline()

    assert model_path.exists(), (
        f"Expected trained model artifact at {model_path} after "
        "run_pipeline(), but it does not exist."
    )
    return model_path


@pytest.fixture()
def legitimate_transaction() -> dict:
    """A transaction that looks like ordinary, low-risk spending."""
    return {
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


@pytest.fixture()
def suspicious_transaction() -> dict:
    """A transaction with many classic fraud signals stacked together.

    Merchant category and device type intentionally match the legitimate
    fixture so the score difference is driven by the behavioural signals
    (amount spike, night hour, country mismatch, velocity, new account),
    not by an unseen-category artefact.
    """
    return {
        "amount": 9500.0,
        "hour": 3,
        "day_of_week": 2,
        "is_weekend": False,
        "merchant_category": "electronics",
        "device_type": "mobile",
        "country_mismatch": True,
        "transactions_last_1h": 12,
        "transactions_last_24h": 15,
        "amount_mean_24h": 80.0,
        "amount_std_24h": 30.0,
        "time_since_last_txn_min": 1.0,
        "account_age_days": 2,
    }
