"""Combine fitted tabular estimators across model families."""

from .adaptive import AdaptivePrediction
from .calibration import CalibratedClassifier, ProbabilityCalibrator
from .disagreement import ClassificationDisagreement, RegressionDisagreement, member_disagreement
from .fitted import FittedClassifierEnsemble, FittedRegressorEnsemble
from .mixture import mix_distributions
from .oof import OOFClassifierEnsemble, OOFRegressorEnsemble, OOFResult, oof_predict
from .prior import PriorCorrectionClassifier
from .weights import EnsembleWeights, learn_ensemble_weights

__all__ = [
    "AdaptivePrediction",
    "CalibratedClassifier",
    "ClassificationDisagreement",
    "EnsembleWeights",
    "FittedClassifierEnsemble",
    "FittedRegressorEnsemble",
    "OOFClassifierEnsemble",
    "OOFRegressorEnsemble",
    "OOFResult",
    "ProbabilityCalibrator",
    "PriorCorrectionClassifier",
    "RegressionDisagreement",
    "learn_ensemble_weights",
    "member_disagreement",
    "mix_distributions",
    "oof_predict",
]
