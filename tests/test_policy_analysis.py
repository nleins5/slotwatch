"""Tests for the threshold-drift and cost-sensitivity helpers."""

from __future__ import annotations

import numpy as np
import pytest

from slotwatch.analysis import (
    alert_rate_matched_threshold,
    calibration_gap,
    choose_budgets_by_cost,
    cost_change_vs_allow_all,
    drift_over_time,
)
from slotwatch.decision import Costs
from slotwatch.evaluation import fpr_at_threshold, threshold_at_fpr


def _data(shift: float = 0.0, n: int = 20_000, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.04).astype(int)
    score = rng.normal(0, 1, n) + 2.0 * y + shift
    amount = rng.gamma(2.0, 50.0, n)
    return y, score, amount


def test_drift_table_reveals_a_score_shift_that_a_fixed_threshold_misses() -> None:
    y_val, s_val, _ = _data(shift=0.0, seed=1)
    thr = threshold_at_fpr(y_val, s_val, 0.01)
    y_new, s_new, _ = _data(shift=0.4, seed=2)  # scores drift upward in the new period
    times = np.arange(len(y_new)) * 60
    table = drift_over_time(times, y_new, s_new, thr, bin_days=3)
    assert table["n"].sum() == len(y_new)
    assert table["fpr"].mean() > 0.01  # fixed threshold now over-flags clean traffic


def test_alert_rate_matching_restores_the_budget_when_scores_drift() -> None:
    y_val, s_val, _ = _data(shift=0.0, seed=1)
    thr = threshold_at_fpr(y_val, s_val, 0.01)
    y_new, s_new, _ = _data(shift=0.4, seed=2)
    fixed = fpr_at_threshold(y_new, s_new, thr)
    matched_thr = alert_rate_matched_threshold(s_val, thr, s_new)
    matched = fpr_at_threshold(y_new, s_new, matched_thr)
    assert abs(matched - 0.01) < abs(fixed - 0.01)


def test_calibration_gap_reports_both_numbers() -> None:
    gap = calibration_gap(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.6, 0.9]))
    assert gap["observed_rate"] == pytest.approx(0.5)
    assert gap["mean_predicted"] == pytest.approx(0.45)


def test_cost_change_is_negative_for_a_good_scorer_and_flips_when_false_positives_are_costly() -> None:
    y, s, amt = _data(seed=3)
    t_s = threshold_at_fpr(y, s, 0.005)
    t_c = threshold_at_fpr(y, s, 0.03)
    cheap = cost_change_vs_allow_all(y, amt, s, t_c, t_s, Costs(120.0, 2.5, 0.75))
    assert cheap["change"] < 0
    pricey = cost_change_vs_allow_all(y, amt, s, t_c, t_s, Costs(1_000_000.0, 2.5, 0.75))
    assert pricey["change"] > 0


def test_cost_optimal_budgets_shrink_when_wrongful_suspension_gets_expensive() -> None:
    y, s, amt = _data(seed=4)
    cheap = choose_budgets_by_cost(y, s, amt, Costs(20.0, 1.0, 0.75))
    pricey = choose_budgets_by_cost(y, s, amt, Costs(5_000.0, 1.0, 0.75))
    assert pricey["suspend_fpr"] <= cheap["suspend_fpr"]
    assert pricey["t_challenge"] <= pricey["t_suspend"]
