"""Feature engineering: causal velocity, NetworkX entity-graph rings, label-delayed entity risk."""

from slotwatch.features.behavioral import add_entity_keys, build_behavioral_features
from slotwatch.features.graph import EntityGraphExtractor
from slotwatch.features.pipeline import FEATURE_DESCRIPTIONS, build_feature_matrix
from slotwatch.features.risk import DelayedRiskEncoder

__all__ = [
    "DelayedRiskEncoder",
    "EntityGraphExtractor",
    "FEATURE_DESCRIPTIONS",
    "add_entity_keys",
    "build_behavioral_features",
    "build_feature_matrix",
]
