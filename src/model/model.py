"""Primary EMG model export for BRI-InferencePipeline (ReactEMG 6-class classifier)."""

from __future__ import annotations

from src.model.base import BaseEMGModel
from src.model.reactemg import Any2Any_Model, LookaheadLogitAggregator, ReactEMGClassifier

Model = ReactEMGClassifier

__all__ = [
    "Any2Any_Model",
    "BaseEMGModel",
    "LookaheadLogitAggregator",
    "Model",
    "ReactEMGClassifier",
]
