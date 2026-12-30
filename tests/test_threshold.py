"""Tests for fraudshield.components.model_evaluation.choose_threshold."""

from __future__ import annotations

import numpy as np
import pytest

from fraudshield.components.model_evaluation import choose_threshold


def overlapping_scores(seed: int = 42, n: int = 2000):
    """Imbalanced labels with overlapping (imperfect) scores."""
    rng = np.random.default_rng(seed)
    y_true = (rng.random(n) < 0.05).astype(int)
    # Fraud scores skew high, legitimate scores skew low, with overlap.
    y_proba = np.where(
        y_true == 1,
        rng.beta(5, 2, size=n),
        rng.beta(2, 5, size=n),
    )
    return y_true, y_proba


class TestChooseThreshold:
    def test_perfect_separation_gives_perfect_metrics_and_zero_cost(self):
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_proba = np.array([0.01, 0.05, 0.10, 0.20, 0.80, 0.90, 0.95, 0.99])

        threshold, metrics = choose_threshold(y_true, y_proba)

        assert 0.0 < threshold <= 1.0
        assert metrics["precision"] == pytest.approx(1.0)
        assert metrics["recall"] == pytest.approx(1.0)
        assert metrics["f1"] == pytest.approx(1.0)
        assert metrics["cost"] == pytest.approx(0.0)

    def test_returns_threshold_and_expected_metric_keys(self):
        y_true, y_proba = overlapping_scores()
        threshold, metrics = choose_threshold(y_true, y_proba)

        assert 0.0 <= threshold <= 1.0
        for key in ("precision", "recall", "f1", "cost"):
            assert key in metrics
        for key in ("precision", "recall", "f1"):
            assert 0.0 <= metrics[key] <= 1.0
        assert metrics["cost"] >= 0

    def test_default_costs_favour_recall_over_precision(self):
        # Missing fraud (fn_cost=50) is far pricier than a false alarm
        # (fp_cost=1), so the chosen threshold should catch most fraud.
        y_true, y_proba = overlapping_scores()
        _, metrics = choose_threshold(y_true, y_proba, fn_cost=50, fp_cost=1)
        assert metrics["recall"] >= 0.8

    def test_higher_fn_cost_lowers_threshold(self):
        y_true, y_proba = overlapping_scores()

        low_fn_threshold, _ = choose_threshold(
            y_true, y_proba, fn_cost=1, fp_cost=50
        )
        high_fn_threshold, _ = choose_threshold(
            y_true, y_proba, fn_cost=50, fp_cost=1
        )

        assert high_fn_threshold < low_fn_threshold

    def test_chosen_threshold_beats_naive_half_on_cost(self):
        y_true, y_proba = overlapping_scores()
        fn_cost, fp_cost = 50, 1

        _, metrics = choose_threshold(
            y_true, y_proba, fn_cost=fn_cost, fp_cost=fp_cost
        )

        predicted_at_half = (y_proba >= 0.5).astype(int)
        fn_at_half = int(((predicted_at_half == 0) & (y_true == 1)).sum())
        fp_at_half = int(((predicted_at_half == 1) & (y_true == 0)).sum())
        cost_at_half = fn_at_half * fn_cost + fp_at_half * fp_cost

        assert metrics["cost"] <= cost_at_half

    def test_accepts_python_lists(self):
        y_true = [0, 0, 1, 1, 0, 1]
        y_proba = [0.1, 0.2, 0.9, 0.8, 0.3, 0.7]
        threshold, metrics = choose_threshold(y_true, y_proba)
        assert 0.0 <= threshold <= 1.0
        assert metrics["cost"] >= 0
