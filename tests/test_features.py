"""Tests for fraudshield.components.feature_engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraudshield.components.feature_engineering import FeatureEngineer, add_features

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

ENGINEERED_COLUMNS = [
    "amount_log",
    "amount_zscore_user",
    "velocity_ratio",
    "is_night",
]


def make_raw_df(**overrides) -> pd.DataFrame:
    """Small deterministic raw frame; each override replaces a column."""
    data = {
        "amount": [50.0, 500.0, 20.0, 1000.0],
        "hour": [14, 3, 10, 23],
        "day_of_week": [2, 2, 5, 6],
        "is_weekend": [False, False, True, True],
        "merchant_category": ["grocery", "electronics", "grocery", "travel"],
        "device_type": ["mobile", "mobile", "desktop", "desktop"],
        "country_mismatch": [False, True, False, False],
        "transactions_last_1h": [0, 8, 1, 2],
        "transactions_last_24h": [3, 10, 4, 5],
        "amount_mean_24h": [50.0, 80.0, 25.0, 200.0],
        "amount_std_24h": [20.0, 30.0, 10.0, 100.0],
        "time_since_last_txn_min": [180.0, 2.0, 60.0, 30.0],
        "account_age_days": [720, 5, 365, 90],
    }
    data.update(overrides)
    return pd.DataFrame(data)


def to_dense_array(transformed) -> np.ndarray:
    """Convert a transformer output (DataFrame / sparse / array) to ndarray."""
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    if hasattr(transformed, "to_numpy"):
        transformed = transformed.to_numpy()
    return np.asarray(transformed, dtype=float)


class TestAddFeatures:
    def test_adds_engineered_columns_and_preserves_rows(self):
        df = make_raw_df()
        out = add_features(df)

        assert len(out) == len(df)
        for column in ENGINEERED_COLUMNS:
            assert column in out.columns
        for column in RAW_COLUMNS:
            assert column in out.columns

    def test_engineered_columns_are_finite(self):
        out = add_features(make_raw_df())
        for column in ENGINEERED_COLUMNS:
            values = pd.to_numeric(out[column], errors="coerce").to_numpy(dtype=float)
            assert np.all(np.isfinite(values)), column

    def test_amount_log_is_monotonic_in_amount(self):
        df = make_raw_df(amount=[10.0, 100.0, 1000.0, 10000.0])
        out = add_features(df)
        logs = out["amount_log"].to_numpy(dtype=float)
        assert np.all(np.diff(logs) > 0)
        # log / log1p of a positive amount above 1 is positive.
        assert np.all(logs > 0)

    def test_amount_zscore_sign_and_zero_at_mean(self):
        df = make_raw_df(
            amount=[50.0, 110.0, 20.0, 50.0],
            amount_mean_24h=[50.0, 50.0, 50.0, 50.0],
            amount_std_24h=[20.0, 20.0, 20.0, 20.0],
        )
        out = add_features(df)
        zscores = out["amount_zscore_user"].to_numpy(dtype=float)
        assert zscores[0] == pytest.approx(0.0, abs=1e-6)
        assert zscores[1] > 0
        assert zscores[2] < 0

    def test_amount_zscore_handles_zero_std(self):
        df = make_raw_df(amount_std_24h=[0.0, 0.0, 0.0, 0.0])
        out = add_features(df)
        values = out["amount_zscore_user"].to_numpy(dtype=float)
        assert np.all(np.isfinite(values))

    def test_is_night_flags_early_hours_not_afternoon(self):
        df = make_raw_df(hour=[2, 14, 3, 12])
        out = add_features(df)
        is_night = out["is_night"].astype(bool).tolist()
        assert is_night[0] is True
        assert is_night[1] is False
        assert is_night[2] is True
        assert is_night[3] is False

    def test_velocity_ratio_rises_with_recent_burst(self):
        df = make_raw_df(
            transactions_last_1h=[0, 9, 1, 5],
            transactions_last_24h=[10, 10, 10, 10],
        )
        out = add_features(df)
        ratios = out["velocity_ratio"].to_numpy(dtype=float)
        assert np.all(ratios >= 0)
        assert ratios[1] > ratios[3] > ratios[2] > ratios[0]

    def test_velocity_ratio_handles_zero_transactions_last_24h(self):
        df = make_raw_df(
            transactions_last_1h=[0, 1, 0, 2],
            transactions_last_24h=[0, 0, 0, 0],
        )
        out = add_features(df)
        values = out["velocity_ratio"].to_numpy(dtype=float)
        assert np.all(np.isfinite(values))


class TestFeatureEngineer:
    def test_fit_returns_self_and_transform_preserves_rows(self):
        df = make_raw_df()
        engineer = FeatureEngineer()
        assert engineer.fit(df) is engineer

        transformed = to_dense_array(engineer.transform(df))
        assert transformed.shape[0] == len(df)
        assert transformed.shape[1] > 0
        assert np.all(np.isfinite(transformed))

    def test_fit_accepts_target(self):
        df = make_raw_df()
        y = pd.Series([0, 1, 0, 0])
        engineer = FeatureEngineer().fit(df, y)
        transformed = to_dense_array(engineer.transform(df))
        assert transformed.shape[0] == len(df)
        assert np.all(np.isfinite(transformed))

    def test_transform_is_deterministic(self):
        df = make_raw_df()
        engineer = FeatureEngineer().fit(df)
        first = to_dense_array(engineer.transform(df))
        second = to_dense_array(engineer.transform(df))
        assert first.shape == second.shape
        np.testing.assert_allclose(first, second)

    def test_transform_handles_unseen_categories(self):
        df = make_raw_df()
        engineer = FeatureEngineer().fit(df)
        expected_width = to_dense_array(engineer.transform(df)).shape[1]

        unseen = make_raw_df(
            merchant_category=["brand_new_category"] * 4,
            device_type=["brand_new_device"] * 4,
        )
        transformed = to_dense_array(engineer.transform(unseen))
        assert transformed.shape == (len(unseen), expected_width)
        assert np.all(np.isfinite(transformed))

    def test_transform_single_row(self):
        df = make_raw_df()
        engineer = FeatureEngineer().fit(df)
        transformed = to_dense_array(engineer.transform(df.iloc[[0]]))
        assert transformed.shape[0] == 1
        assert np.all(np.isfinite(transformed))
