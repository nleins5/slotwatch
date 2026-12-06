"""Evaluation metrics and decision-cost analysis."""

from slotwatch.evaluation.metrics import (
    block_bootstrap_ci,
    fpr_at_threshold,
    pr_auc,
    recall_at_fpr,
    recall_at_threshold,
    roc_auc,
    threshold_at_fpr,
)

__all__ = [
    "block_bootstrap_ci",
    "fpr_at_threshold",
    "pr_auc",
    "recall_at_fpr",
    "recall_at_threshold",
    "roc_auc",
    "threshold_at_fpr",
]
