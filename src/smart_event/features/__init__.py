"""Temporal splitting and causal feature engineering modules."""

from smart_event.features.engineering import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    FeatureBuilder,
    add_causal_history_features,
    add_static_features,
)
from smart_event.features.splits import (
    EventSplits,
    intra_event_registration_split,
    temporal_event_split,
)

__all__ = [
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "FeatureBuilder",
    "EventSplits",
    "add_causal_history_features",
    "add_static_features",
    "temporal_event_split",
    "intra_event_registration_split",
]
