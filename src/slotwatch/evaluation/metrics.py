"""Evaluation metrics for rare-event abuse detection (no accuracy)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(average_precision_score(y, score))


def roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    return float(roc_auc_score(y, score))


def threshold_at_fpr(y: np.ndarray, score: np.ndarray, target_fpr: float) -> float:
    """Score threshold such that flagging `score > threshold` flags at most `target_fpr` of negatives.

    Ties never push the false-positive rate above the budget (it may land below it).
    """
    if not 0.0 <= target_fpr < 1.0:
        raise ValueError("target_fpr must be in [0, 1)")
    neg = np.sort(np.asarray(score)[np.asarray(y) == 0])[::-1]
    k = int(np.floor(target_fpr * len(neg)))
    return float(neg[k]) if k < len(neg) else float("-inf")


def fpr_at_threshold(y: np.ndarray, score: np.ndarray, threshold: float) -> float:
    neg = np.asarray(score)[np.asarray(y) == 0]
    return float((neg > threshold).mean()) if len(neg) else float("nan")


def recall_at_threshold(y: np.ndarray, score: np.ndarray, threshold: float) -> float:
    pos = np.asarray(score)[np.asarray(y) == 1]
    return float((pos > threshold).mean()) if len(pos) else float("nan")


def recall_at_fpr(y: np.ndarray, score: np.ndarray, target_fpr: float) -> float:
    """Recall using a threshold chosen on THESE labels ('oracle' threshold)."""
    return recall_at_threshold(y, score, threshold_at_fpr(y, score, target_fpr))


def block_bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y: np.ndarray,
    score: np.ndarray,
    blocks: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Resample whole blocks (e.g. days) with replacement: rows of one day are not independent."""
    rng = np.random.default_rng(seed)
    y, score, blocks = np.asarray(y), np.asarray(score), np.asarray(blocks)
    uniq, inverse = np.unique(blocks, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == i) for i in range(len(uniq))]
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([rows_of[i] for i in pick])
        if y[idx].sum() == 0:
            continue
        stats.append(metric(y[idx], score[idx]))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)
