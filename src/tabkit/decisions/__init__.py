"""Opt-in decision rules for fitted classifiers."""

from .multiclass import MulticlassDecisionThreshold
from .threshold import BinaryDecisionThreshold

__all__ = ["BinaryDecisionThreshold", "MulticlassDecisionThreshold"]
