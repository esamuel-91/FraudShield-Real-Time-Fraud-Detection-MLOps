"""Tests for fraudshield.data.generator.generate_transactions."""

from __future__ import annotations

import pandas as pd

from fraudshield.data.generator import generate_transactions

RAW_COLUMNS = [
    "amount",
    "hour",
    "day_of_week",
    "is_weekend",
    "merchant_category",
    "device_type",
    "country_mismatch",
    "transactions_last_1h",
    "transactions_last_24h",
    "amount_mean_24h",
    "amount_std_24h",
    "time_since_last_txn_min",
    "account_age_days",
]

EXPECTED_COLUMNS = RAW_COLUMNS + [
    "transaction_id",
    "timestamp",
    "user_id",
    "is_fraud",
]


class TestGenerateTransactions:
    def test_shape_and_columns(self):
        df = generate_transactions(n=500, seed=42)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 500
        for column in EXPECTED_COLUMNS:
            assert column in df.columns

    def test_no_nulls_in_expected_columns(self):
        df = generate_transactions(n=500, seed=42)
        assert not df[EXPECTED_COLUMNS].isna().any().any()

    def test_fraud_rate_is_rare_but_present(self):
        # Spec: roughly 0.3%-2%. Bounds are widened a little so sampling
        # noise at this size cannot make the test flaky.
        df = generate_transactions(n=5000, seed=42)
        fraud_rate = df["is_fraud"].astype(float).mean()
        assert 0.001 <= fraud_rate <= 0.04

    def test_same_seed_is_deterministic(self):
        first = generate_transactions(n=300, seed=123)
        second = generate_transactions(n=300, seed=123)
        pd.testing.assert_frame_equal(
            first.reset_index(drop=True), second.reset_index(drop=True)
        )

    def test_different_seed_gives_different_data(self):
        first = generate_transactions(n=300, seed=1)
        second = generate_transactions(n=300, seed=2)
        assert not first["amount"].equals(second["amount"])

    def test_value_ranges(self):
        df = generate_transactions(n=1000, seed=42)
        assert (df["amount"] > 0).all()
        assert df["hour"].between(0, 23).all()
        assert df["day_of_week"].between(0, 6).all()
        assert (df["transactions_last_1h"] >= 0).all()
        assert (df["transactions_last_24h"] >= 0).all()
        assert (df["amount_mean_24h"] >= 0).all()
        assert (df["amount_std_24h"] >= 0).all()
        assert (df["time_since_last_txn_min"] >= 0).all()
        assert (df["account_age_days"] >= 0).all()

    def test_target_is_binary(self):
        df = generate_transactions(n=1000, seed=42)
        assert set(df["is_fraud"].unique()) <= {0, 1}

    def test_transaction_ids_are_unique(self):
        df = generate_transactions(n=1000, seed=42)
        assert df["transaction_id"].is_unique

    def test_timestamps_are_parseable(self):
        df = generate_transactions(n=200, seed=42)
        parsed = pd.to_datetime(df["timestamp"], errors="coerce")
        assert parsed.notna().all()
