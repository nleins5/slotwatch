"""Tests for metrics, tiers, expected cost, and exact TreeSHAP reason codes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from slotwatch.decision import ALLOW, CHALLENGE, SUSPEND, Costs, assign_tiers, expected_cost
from slotwatch.evaluation import (
    block_bootstrap_ci,
    fpr_at_threshold,
    recall_at_fpr,
    recall_at_threshold,
    threshold_at_fpr,
)
from slotwatch.models import reason_codes, train_scorer


def test_threshold_respects_the_fpr_budget_even_with_ties() -> None:
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(1000), np.ones(50)].astype(int)
    score = np.round(np.r_[rng.normal(0, 1, 1000), rng.normal(2, 1, 50)], 1)  # many ties
    for budget in (0.005, 0.03, 0.2):
        thr = threshold_at_fpr(y, score, budget)
        assert fpr_at_threshold(y, score, thr) <= budget + 1e-12
    assert recall_at_fpr(y, score, 0.2) > recall_at_fpr(y, score, 0.005)


def test_recall_and_fpr_at_a_fixed_threshold() -> None:
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.4])
    assert fpr_at_threshold(y, s, 0.5) == pytest.approx(0.25)
    assert recall_at_threshold(y, s, 0.5) == pytest.approx(0.5)


def test_block_bootstrap_interval_brackets_the_estimate() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(4000) < 0.05).astype(int)
    s = y * 1.5 + rng.normal(0, 1, 4000)
    blocks = np.repeat(np.arange(40), 100)
    lo, hi = block_bootstrap_ci(lambda a, b: recall_at_fpr(a, b, 0.05), y, s, blocks, n_boot=100)
    assert lo < recall_at_fpr(y, s, 0.05) < hi


def test_tiers_and_cost_accounting() -> None:
    score = np.array([0.1, 0.5, 0.9, 0.95])
    y = np.array([0, 1, 1, 0])
    amt = np.array([10.0, 100.0, 200.0, 50.0])
    tiers = assign_tiers(score, challenge_threshold=0.4, suspend_threshold=0.92)
    assert tiers.tolist() == [ALLOW, CHALLENGE, CHALLENGE, SUSPEND]
    c = Costs(false_positive_suspend=120.0, false_positive_challenge=2.5, challenge_deterrence_rate=0.75)
    cost = expected_cost(y, amt, tiers, c)
    assert cost["fraud_loss"] == pytest.approx(0.25 * (100 + 200))  # both frauds challenged
    assert cost["false_positive_cost"] == pytest.approx(120.0)  # clean user suspended
    with pytest.raises(ValueError):
        assign_tiers(score, 0.9, 0.5)


def test_treeshap_contributions_sum_to_the_raw_score_and_reasons_are_positive() -> None:
    rng = np.random.default_rng(2)
    n = 3000
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    y = ((X["a"] + 0.5 * X["b"] + rng.normal(0, 0.5, n)) > 1.0).astype(int).to_numpy()
    scorer = train_scorer(X.iloc[:2000], y[:2000], X.iloc[2000:], y[2000:], params={"num_leaves": 15}, max_rounds=60)

    contrib = scorer.contributions(X.iloc[2000:2100])
    raw = scorer.booster.predict(X.iloc[2000:2100], num_iteration=scorer.best_iteration, raw_score=True)
    np.testing.assert_allclose(contrib.sum(axis=1), raw, rtol=1e-4, atol=1e-4)

    codes = reason_codes(contrib, list(X.columns), {"a": "feature A"}, top_k=2)
    assert all(len(r) <= 2 for r in codes)
    assert all(c[2] > 0 for r in codes for c in r)
    top = max(range(100), key=lambda i: raw[i])
    assert codes[top][0][0] == "a"  # the dominant driver of the highest-scored row is feature a
