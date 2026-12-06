"""Threshold-drift and cost-sensitivity analysis for the three-tier policy."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from slotwatch.decision import Costs, assign_tiers, expected_cost
from slotwatch.evaluation import fpr_at_threshold, recall_at_threshold, threshold_at_fpr


def drift_over_time(
    times: np.ndarray,
    y: np.ndarray,
    score: np.ndarray,
    threshold: float,
    bin_days: int = 7,
) -> pd.DataFrame:
    """Realised false-positive rate, recall and alert rate per time bin for ONE fixed threshold."""
    times, y, score = np.asarray(times), np.asarray(y), np.asarray(score)
    bins = ((times - times.min()) // (bin_days * 86_400)).astype(int)
    rows = []
    for b in np.unique(bins):
        m = bins == b
        yy, ss = y[m], score[m]
        rows.append(
            {
                "bin": int(b),
                "n": int(m.sum()),
                "n_fraud": int(yy.sum()),
                "fraud_rate": float(yy.mean()),
                "alert_rate": float((ss > threshold).mean()),
                "fpr": fpr_at_threshold(yy, ss, threshold),
                "recall": recall_at_threshold(yy, ss, threshold),
            }
        )
    return pd.DataFrame(rows)


def alert_rate_matched_threshold(reference_score: np.ndarray, reference_threshold: float, new_score: np.ndarray) -> float:
    """Label-free threshold: flag the same SHARE of traffic on `new_score` as the reference flagged.

    It needs no labels from the new period, so it can be recomputed continuously; it corrects
    score drift but not a change in true fraud prevalence.
    """
    rate = float((np.asarray(reference_score) > reference_threshold).mean())
    return float(np.quantile(np.asarray(new_score), 1.0 - rate))


def calibration_gap(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Mean predicted probability versus observed fraud rate."""
    return {"mean_predicted": float(np.mean(p)), "observed_rate": float(np.mean(y))}


def cost_change_vs_allow_all(
    y: np.ndarray,
    amount: np.ndarray,
    score: np.ndarray,
    t_challenge: float,
    t_suspend: float,
    costs: Costs,
) -> dict[str, float]:
    tiers = assign_tiers(score, t_challenge, t_suspend)
    policy = expected_cost(y, amount, tiers, costs)["total"]
    baseline = expected_cost(y, amount, np.zeros(len(y), dtype=np.int8), costs)["total"]
    return {"policy": policy, "allow_all": baseline, "change": (policy - baseline) / baseline if baseline else float("nan")}


def choose_budgets_by_cost(
    y: np.ndarray,
    score: np.ndarray,
    amount: np.ndarray,
    costs: Costs,
    suspend_grid: Sequence[float] = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02),
    challenge_grid: Sequence[float] = (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12),
) -> dict[str, float]:
    """Pick the (suspend FPR, challenge FPR) budgets minimising expected cost on the GIVEN data."""
    best: dict[str, float] | None = None
    for s_fpr in suspend_grid:
        t_s = threshold_at_fpr(y, score, s_fpr)
        for c_fpr in challenge_grid:
            if c_fpr < s_fpr:
                continue
            t_c = threshold_at_fpr(y, score, c_fpr)
            total = expected_cost(y, amount, assign_tiers(score, t_c, t_s), costs)["total"]
            if best is None or total < best["cost"]:
                best = {"suspend_fpr": s_fpr, "challenge_fpr": c_fpr, "t_suspend": t_s, "t_challenge": t_c, "cost": total}
    assert best is not None
    return best
