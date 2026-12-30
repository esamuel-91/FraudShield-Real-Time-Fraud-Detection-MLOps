"""Tests for fraudshield.components.drift_detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraudshield.components.drift_detection import (
    drift_report,
    population_stability_index,
)


def normal_sample(seed: int, n: int = 5000, mean: float = 0.0, std: float = 1.0):
    return np.random.default_rng(seed).normal(loc=mean, scale=std, size=n)


class TestPopulationStabilityIndex:
    def test_identical_distributions_have_near_zero_psi(self):
        sample = normal_sample(seed=42)
        psi = population_stability_index(sample, sample.copy())
        assert isinstance(psi, float)
        assert 0.0 <= psi < 0.01

    def test_same_distribution_different_sample_has_small_psi(self):
        expected = normal_sample(seed=1)
        actual = normal_sample(seed=2)
        psi = population_stability_index(expected, actual)
        assert 0.0 <= psi < 0.1

    def test_shifted_distribution_has_large_psi(self):
        expected = normal_sample(seed=1, mean=0.0)
        actual = normal_sample(seed=2, mean=2.0)
        psi = population_stability_index(expected, actual)
        assert psi > 0.25

    def test_psi_grows_with_shift_size(self):
        expected = normal_sample(seed=7, mean=0.0)
        small_shift = population_stability_index(
            expected, normal_sample(seed=8, mean=0.3)
        )
        large_shift = population_stability_index(
            expected, normal_sample(seed=8, mean=1.5)
        )
        assert large_shift > small_shift

    def test_psi_is_non_negative_and_finite(self):
        expected = normal_sample(seed=3)
        actual = normal_sample(seed=4, mean=0.5, std=2.0)
        psi = population_stability_index(expected, actual, bins=10)
        assert np.isfinite(psi)
        assert psi >= 0.0

    def test_accepts_lists_and_custom_bins(self):
        expected = normal_sample(seed=5, n=2000).tolist()
        actual = normal_sample(seed=6, n=2000).tolist()
        psi = population_stability_index(expected, actual, bins=5)
        assert np.isfinite(psi)
        assert psi >= 0.0


class TestDriftReport:
    def _frames(self):
        rng = np.random.default_rng(42)
        reference = pd.DataFrame(
            {
                "amount": rng.normal(loc=100.0, scale=20.0, size=5000),
                "hour": rng.integers(0, 24, size=5000).astype(float),
            }
        )
        return reference

    def test_no_drift_when_current_matches_reference(self):
        reference = self._frames()
        report = drift_report(reference, reference.copy(), ["amount", "hour"])

        assert set(report.keys()) == {"amount", "hour"}
        for column in ("amount", "hour"):
            assert isinstance(report[column]["psi"], float)
            assert report[column]["psi"] < 0.1
            assert not report[column]["drifted"]

    def test_shifted_column_is_flagged_and_stable_column_is_not(self):
        reference = self._frames()
        current = reference.copy()
        current["amount"] = current["amount"] + 200.0  # 10 sigma shift

        report = drift_report(reference, current, ["amount", "hour"])

        assert report["amount"]["psi"] > report["hour"]["psi"]
        assert report["amount"]["drifted"]
        assert not report["hour"]["drifted"]

    def test_report_only_covers_requested_columns(self):
        reference = self._frames()
        report = drift_report(reference, reference.copy(), ["amount"])
        assert list(report.keys()) == ["amount"]
        assert set(report["amount"].keys()) >= {"psi", "drifted"}
