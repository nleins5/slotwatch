"""Models: LightGBM scorer (TreeSHAP reason codes) and a transparent rule baseline."""

from slotwatch.models.baseline import RULE_WEIGHTS, rule_score
from slotwatch.models.lgbm import DEFAULT_PARAMS, TrainedScorer, reason_codes, train_scorer

__all__ = [
    "DEFAULT_PARAMS",
    "RULE_WEIGHTS",
    "TrainedScorer",
    "reason_codes",
    "rule_score",
    "train_scorer",
]
